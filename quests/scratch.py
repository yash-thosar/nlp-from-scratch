a = [[1, 2], [3, 4]]
b = [[5, 6], [7, 8]]

c = [a, b]
d = [z for y in c for x in y for z in x]
print(d)
