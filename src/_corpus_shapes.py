import ast

FACTORIES = {"torch.rand", "torch.randn", "torch.zeros", "torch.ones", "torch.empty", "torch.full", "torch.randint"}

def literal_shapes(expression):
    """Inspect tensor factories in the forward-input recipe; never evaluate code."""
    tree = ast.parse(expression, mode="eval")
    shapes, factories, unresolved = [], 0, 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name not in FACTORIES:
            continue
        factories += 1
        try:
            size = next((kw.value for kw in node.keywords if kw.arg == "size"), None)
            if size is not None:
                shape = ast.literal_eval(size)
            elif name == "torch.randint":
                # randint(high, size) or randint(low, high, size)
                shape = ast.literal_eval(node.args[-1])
            elif name == "torch.full" or (len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple))):
                shape = ast.literal_eval(node.args[0])
            else:
                shape = tuple(ast.literal_eval(arg) for arg in node.args)
            shape = tuple(shape)
            if not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in shape):
                raise ValueError("Nonliteral shape")
            shapes.append(shape)
        except (ValueError, TypeError, IndexError):
            unresolved += 1
    return shapes, factories, unresolved
