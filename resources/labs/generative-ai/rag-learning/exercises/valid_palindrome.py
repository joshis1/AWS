'''
  Iterating through the input:  Time - O(len(text)), auxilary space - 0(1)
  Building the list: Time - O(len(text)), auxilary space O(len(text))
  Joining the characters: Time O(len(text)). Auxilary space (O (len(tex)) -- strings are immutable so new 
   string is created.
   Reversing the string - time O(len(text) -- must be view only, auxilary space -O(len(text) 
   String comparison - O(len(text) and auxilary space - O(1)
'''


def is_palindrome(text: str) -> bool:
    list_str = []
    for ch in text:
        if ch.isalnum():
            list_str.append(ch.lower())
    normalised_string = "".join(list_str)
    return normalised_string == normalised_string[::-1]




if __name__ == '__main__':
    print(is_palindrome("A man, a plan, a canal: Panama"))
    print(is_palindrome("race a car"))
    print(is_palindrome(" "))     

