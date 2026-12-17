# 214 — Stack fundamentals

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **stack** is an abstract data type that is a **last-in, first-out (LIFO)** collection: "the last element added is the first one to be removed. Like a pile of pancakes, the pancakes are both added and removed from the top. So when removing a pancake, it will always be the last pancake you added." (W3Schools: https://www.w3schools.com/python/python_dsa_stacks.asp). "Picture a pile of dirty plates in your sink. As you add more plates, you bury the old ones further down. When you take a plate off the top to wash it, you're taking the last plate you put in." (Interview Cake: https://www.interviewcake.com/concept/java/stack).

Formally: "In computer science, a stack is an **abstract data type** that serves as a collection of elements with two main operations: **Push**, which adds an element to the collection, and **Pop**, which removes the most recently added element." (Wikipedia: https://en.wikipedia.org/wiki/Stack_(data_structure)). "A stack has one end which is the only position at which the push and pop operations may occur, the *top* of the stack, and is fixed at the other end, the *bottom*." You can only ever touch the top — that constraint is what makes every operation cheap.

## The essential vs the non-essential operations

The precise ADT core is **two** operations. Wikipedia: "In many implementations, a stack has more operations than the essential **'push' and 'pop'** operations. An example of a non-essential operation is **'top of stack', or 'peek'**, which observes the top element without removing it from the stack." "Since this can be broken down into a **'pop' followed by a 'push'** to return the same data to the stack, it is not considered an essential operation." So peek is a convenience built on top of the two real ops.

The **five operations** every implementation exposes (W3Schools): **Push** (add on top), **Pop** (remove + return top), **Peek** (return top without removing), **isEmpty** (is it empty?), **Size** (how many elements?). In Python: `stack.append(x)` = push, `stack.pop()` = pop, `stack[-1]` = peek; `len(stack) == 0` = isEmpty. All five run in **O(1)** (amortized O(1) on a dynamic array): "Push (add to top), pop (remove from top), and peek are all O(1)." (Interview Cake.) The array-based variant of this is amortized O(1): "adding items to or removing items from the end of a dynamic array requires **amortized O(1)** time." (Wikipedia.)

## The two backings: array vs linked list

"The data structure as a stack is not identified by the implementation but by the **interface**: the user is only allowed to pop or push items onto an array or linked list, and a few other auxiliary operations are possible." (Wikipedia.) So a stack is *an interface* (LIFO at the top) that can be backed by two very different storage choices.

**Array/dynamic-array backing** — the practical Python form. W3Schools: a `Stack` class over a list:
```python
class Stack:
    def __init__(self):
        self.stack = []
    def push(self, item): self.stack.append(item)
    def pop(self):
        if self.isEmpty(): return "Stack is empty"
        return self.stack.pop()
    def peek(self):
        if self.isEmpty(): return "Stack is empty"
        return self.stack[-1]
    def isEmpty(self): return len(self.stack) == 0
    def size(self): return len(self.stack)
```
The W3Schools trade-off table: array pros = **memory-efficient** ("array elements do not hold the next element's address like a linked list node does") + **easy to implement and understand** ("uses less code than using a linked list"); array con = **fixed size** ("an array occupies a fixed region of memory ... if the array is full, it can't hold any more elements" — which the *dynamic* array fixes). Wikipedia's pseudocode for the bounded array model is a three-element structure — `maxsize`, `top` (count of items so far = where the next push goes), `items` — with push checking `top = maxsize` (**overflow**) and pop checking `top = 0` (**underflow**):
```
push(stk, x):  if stk.top = stk.maxsize: overflow
               stk.items[stk.top] ← x; stk.top ← stk.top + 1
pop(stk):      if stk.top = 0: underflow
               stk.top ← stk.top − 1; return stk.items[stk.top]
```
A dynamic array removes the fixed-size con: "it is possible to implement a stack that grows or shrinks as needed" (Wikipedia) — this is exactly what Python's list is.

**Linked-list backing** — the from-scratch form. Push = make a new node, point it at the old head, set the head to it — "the node is stored wherever there is free space in memory, ... when adding or removing a node, the other nodes don't have to shift." Pop = take the head and advance to `head.next`. W3Schools' full class:
```python
class Node:
    def __init__(self, value):
        self.value = value
        self.next = None
class Stack:
    def __init__(self):
        self.head = None
        self.size = 0
    def push(self, value):
        new_node = Node(value)
        if self.head: new_node.next = self.head
        self.head = new_node
        self.size += 1
    def pop(self):
        if self.isEmpty(): return "Stack is empty"
        popped = self.head
        self.head = self.head.next
        self.size -= 1
        return popped.value
    def peek(self):
        if self.isEmpty(): return "Stack is empty"
        return self.head.value
```
W3Schools' trade-off table: linked-list pros = **dynamic size** ("the stack can grow and shrink dynamically, unlike an array"); cons = **extra memory** ("each stack element must hold the address of the next element") + **readability** ("the code can be harder to read and write because it is longer and more complex"). Wikipedia's pseudocode for the linked-list model is a `frame` (`data`, `next`) plus a `stack` (`head`, `size`) with push at the head ("**overflow is impossible in this implementation (unless memory runs out)**") and pop at the head. Interview Cake's one-line op mapping: linked list = push is "insert at head," pop is "remove from head"; dynamic array = push is "append," pop is "remove the last element."

**Failure modes.** Two named states: **underflow** ("if the stack is empty, executing either the 'peek' or 'pop' operation causes an **underflow** condition" — Wikipedia) and **overflow** ("if the stack is full and there isn't enough room to hold another element, the stack is in a state of **stack overflow**" — Wikipedia). Both are why every implementation above returns a string like `"Stack is empty"` on a pop/peek of an empty stack.

## Why it's useful: the canonical uses

The three interview uses (Interview Cake):
1. **The call stack** — "a stack that tracks function calls in a program. When a function returns, which function do we 'pop' back to? The last one that 'pushed' a function call." Wikipedia deepens this: "almost all **calling conventions** ... use a special stack (the **call stack**) to hold information about procedure/function calling and nesting ... each called procedure stores the procedure's return information (in yellow) and local data by pushing them onto the stack." This is why recursion *is* a stack you don't manage: the compiler pushes a frame per call and pops it on return.
2. **Depth-first search** — "uses a stack (sometimes the call stack) to track which nodes to visit next." Wikipedia: "the prototypical example of a backtracking algorithm is **depth-first search** ... this can be achieved using a stack, by pushing the last correct point onto the stack and popping it when you take a wrong path." DFS/backtracking is the canonical *algorithmic* use — the stack is the working memory of "where I was before I tried the wrong branch."
3. **String parsing** — "stacks turn out to be useful for several kinds of string parsing" (Interview Cake links its own bracket-validator question). Wikipedia: "calculators that employ **reverse Polish notation** use a stack structure to hold values. ... Many compilers use a stack to parse syntax before translating it into low-level code. Most programming languages are **context-free languages**, which can be parsed by stack-based machines." This is the home of **valid parentheses matching** (item 215): scan left-to-right, push openers, pop on a matching closer, and reject if the stack empties before the input does.

Beyond those three, Wikipedia's full applications list:
- **Stack-oriented machines**: "many programming languages are **stack-oriented**, meaning they define most basic operations ... as taking arguments from the stack and putting the return value back on the stack. For example, PostScript has a return stack and an operand stack. Many **virtual machines** are also stack-oriented, including the **p-code machine** and the **Java Virtual Machine**."
- **Efficient algorithms** (stacks as the *primary* data structure, separate from the call stack): **Graham scan** (convex hull — "maintains the convex hull of a subset of the input in a stack, and when a new point is added uses it to find and remove concavities"); the **nearest-smaller-values** problem ("for each element, pop until the top is smaller, then push the current element"); and the **nearest-neighbor chain** algorithm (agglomerative hierarchical clustering).

## The Java caveat (interview real-world)

"Java has a built-in stack implementation, but it is better to use a **Deque** instead. The stack implementation has several big flaws: it has no interface and extends the **Vector** class, which has **thread-synchronization overhead**." (Interview Cake.) So the Java interview answer is a `Deque` (or your own DLL-backed stack), not `java.util.Stack`.

## The single fact

**A stack is a LIFO collection whose only legal position is the top, and that constraint is what makes it fast: push and pop (the two essential ops) are O(1) — amortized O(1) on a dynamic array, strictly O(1) on a linked list with a head pointer — and everything else (peek, size, isEmpty) is a trivial consequence of touching the top. The implementation choice is orthogonal to the interface: a dynamic-array backing gives memory efficiency and simplicity at the cost of fixed size (a con the dynamic array erases), while a linked-list backing gives a dynamic size but at the cost of per-node next-pointer memory and more code. The named failure modes are overflow (push past capacity) and underflow (pop/peek on empty). And the whole point of the LIFO discipline is the applications: the call stack (recursion/VMs/stack-oriented machines), backtracking/DFS (working memory for "undo the wrong branch"), and string parsing (the stack holds the openers, and the next item's valid parentheses is its child). The next item, 215 "valid parentheses matching," is exactly the string-parsing use with the stack as the primary data structure — push an opener, pop a closer, reject if the stack empties early or has leftovers at the end.**

## What is still missing
- A **worked LIFO trace** of push/pop/peek/size on a small sequence (W3Schools has the class + demo output; Interview Cake has the plate analogy; neither walks one line-by-line through a 5-op sequence). (Lab work.)
- The **array `top`-index model in Python** (Wikipedia has the pseudocode; a Python translation is a small lab exercise). (Lab work.)
- A **max-stack** (O(1) `get_max`) and a **queue-from-two-stacks** implementation — both flagged as follow-ups by Interview Cake, not implemented here. (Lab / follow-up.)
- The next item: 215 "Valid parentheses matching."

## Next targets
- Item 215: "Valid parentheses matching" (Stacks & queues > Stack fundamentals)
- Item 216 onward: continue the stack/queue lane.
