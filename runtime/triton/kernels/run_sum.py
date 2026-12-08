@triton.jit
def combine_sorted_run(left_key, left, right_key, right):
    return right_key, tl.where(left_key == right_key, left + right, right)
