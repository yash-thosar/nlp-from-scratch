# Python 

Convert list to string:
```python

"".join(list)

```

Iterate over multiple lists together:

```python

import itertools

num = [1, 2, 3]
color = ['red', 'white', 'black']
value = [255, 256]

for a, b, c in zip(num, color, value):
    print(a, b, c)


```

Add 1 at certain indices:

```python 

# Input should be a tuple of two lists, not a list of pairs
np.add.at(N, (ids[:-1], ids[1:]), 1)


```
Random number generator
It is better to generate random numbers using numpy.random.default_rng
```python

rng = np.random.default_rng()
rng.standard_normal()

```

# Neovim

Shift between Buffers: 
```

Shift + h/l

```

Close Buffers
```

Space b d

```

Shift between Current file to file exp or terminal
```

Ctrl + h/j/k/l

```
