"""All-to-all built from point-to-point ops (part 3).

    all_to_all_single(input, output_split_sizes, input_split_sizes, group) -> output   plain tensors
    all_to_all(input, output_split_sizes, input_split_sizes, group) -> output          differentiable

Semantics are those of torch.distributed.all_to_all_single: rank r splits `input` along dim 0 into chunks of
input_split_sizes rows and sends chunk j to rank j of the group; the output concatenates, along dim 0, the
chunks received from ranks 0, 1, ..., n-1 (output_split_sizes rows each). Splits may be uneven, and zero.
None means equal splits: input.shape[0] // n rows to and from every rank.
Only P2P ops are allowed here: isend / irecv / batch_isend_irecv (send / recv if you order them carefully).
"""

import torch
import torch.distributed as dist


# Часть 3. All-to-all из P2P (3 балла)
# All-to-all — коллектив Ulysses и expert parallel: ранг r режет свой тензор по dim 0 на куски по input_split_sizes
# строк и отправляет кусок j рангу j. На выходе — куски, полученные от рангов 0, 1, …, N−1, склеенные 
# по dim 0 (по output_split_sizes строк). 
# Семантика та же, что у torch.distributed.all_to_all_single. 
# В NCCL all-to-all именно так и устроен: это группа send/recv. В torch 2.15 gloo уже умеет all-to-all, 
# но здесь его использовать нельзя (тесты это проверяют). Зато тесты берут его как эталон.

# В mtf/parallel/comm.py реализуйте:

# all_to_all_single(input, output_split_sizes, input_split_sizes, group) на P2P-операциях. 
# Сплиты бывают неравными и нулевыми, None значит поровну. Группа может быть подгруппой: номер ранга в группе ≠ глобальный.
# _AllToAll: autograd.Function для дифференцируемого all_to_all. Каким должен быть градиент, 
# если all-to-all — просто перестановка строк между рангами?

def count_split_size(input, group):
    n = dist.get_world_size(group)
    return [input.shape[0] // n for _ in range(n)]

def all_to_all_single(input: torch.Tensor, output_split_sizes=None, input_split_sizes=None, group=None) -> torch.Tensor:
    """Part 3. All-to-all of the rows of `input` with P2P ops (no autograd)."""
    r = dist.get_rank(group)
    n = dist.get_world_size(group)

    if input_split_sizes is None:
        input_split_sizes = count_split_size(input, group)

    if output_split_sizes is None:
        output_split_sizes = count_split_size(input, group)

    input = input.contiguous()
    
    sliced_input = torch.split(input, split_size_or_sections=input_split_sizes, dim=0)
    sliced_output = list(sliced_input)

    works = []

    for i in range(len(sliced_input)):
        if i == 0: continue

        group_dst = (r + i) % n
        group_src = (r - i) % n

        sliced_output[group_src] = torch.empty(
            size=(output_split_sizes[group_src], *input.shape[1:]),
            dtype=sliced_input[group_src].dtype,
            device=sliced_input[group_src].device
        )

        works.append(dist.isend(sliced_input[group_dst], group_dst=group_dst, group=group))
        works.append(dist.irecv(sliced_output[group_src], group_src=group_src, group=group))

    for work in works:
        work.wait()

    return torch.cat(sliced_output, dim=0)



class _AllToAll(torch.autograd.Function):
    """Part 3. Differentiable all-to-all: what is the gradient of a permutation of rows between ranks?"""

    @staticmethod
    def forward(ctx, input, output_split_sizes, input_split_sizes, group):
        output = all_to_all_single(
            input=input, 
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes, 
            group=group
        )
        ctx.group = group
        if output_split_sizes is None:
            output_split_sizes = count_split_size(input, group)
        if input_split_sizes is None:
            input_split_sizes = count_split_size(input, group)
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        return output

    @staticmethod
    def backward(ctx, grad_output):
        group = ctx.group
        output_split_sizes = ctx.output_split_sizes
        input_split_sizes = ctx.input_split_sizes

        grads = all_to_all_single(
            grad_output, 
            output_split_sizes=input_split_sizes, 
            input_split_sizes=output_split_sizes, 
            group=group
        )
        return grads, None, None, None


def all_to_all(input: torch.Tensor, output_split_sizes=None, input_split_sizes=None, group=None) -> torch.Tensor:
    """Differentiable all-to-all (see the module docstring)."""
    return _AllToAll.apply(input, output_split_sizes, input_split_sizes, group or dist.group.WORLD)
