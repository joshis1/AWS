import heapq

'''
n - number of elements in the list
Time complexity = O(n * logk)

Auxilary Space complexity = O(k) 


'''

def find_kth_largest(nums: list[int], k: int) -> int:
    heap = []
    for index, num in enumerate(nums):
        if index < k:
            heapq.heappush(heap,num)
        else:
            if num > heap[0]:
                heapq.heapreplace(heap,num)
    return heap[0]


if __name__ == "__main__":
    nums = [3, 2, 1, 5, 6, 4]
    k = 2
    print(find_kth_largest(nums, k))