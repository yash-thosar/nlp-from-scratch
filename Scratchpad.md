# Python 

```python


```

# Loading text n shi
Load from a .npy file

```python

import numpy as np

b = np.load('geekfile.npy')

```

load text files in python

```python
import numpy as np

data = np.loadtxt(
    "example.txt",
    dtype=int,
    delimiter=','
)

# FOR CSV

import numpy as np

data = np.loadtxt(
    "csv1.txt",
    delimiter=","   
)

# Delimiter \n doesn't work with numpy.loadtxt. USE Path.read_text() instead
itos = Path(DATA / "vocab.txt").read_text(encoding="UTF-8")

```

# List ops
Convert list to string:
```python

"".join(list)

```
Get index of any element: 
```python

list_name.index(element)

```
Split list based on a specific element: 
```python
result = []
for k, g in groupby(list_name, lambda x: condition):
    if not k:
        result.append(list(g))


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
# Dict Shi

Counter

```python
# Counting is better with Python list than Numpy scalars
from collections import Counter
counter = some_list.Counter()

```



# Numpy shi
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
