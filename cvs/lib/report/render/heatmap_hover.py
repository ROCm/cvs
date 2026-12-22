'''
Copyright 2025 Advanced Micro Devices Inc.
All rights reserved.

One shape rule for a heatmap's optional per-cell side grids.

Two of them exist: ``hover`` (tooltip text) and ``cell_status`` (the verdict
that colours the cell). Both are strings shaped exactly like ``values``, so
they share one shape rule rather than two that can drift apart.

Three places need it and must agree: the dataset builder normalizing a
per-node heatmap, the Run Deck renderer drawing a cluster grid published
through ``_meta`` (which the builder copies through unchecked), and the
topology heatmap builder that assembles those grids. They differ only in what
they do about a bad grid -- two drop it, one refuses to build -- so the
decision is returned rather than taken here.

This lives under ``render/`` because the renderer cannot import the dataset
builder package: that pulls in pydantic, which the renderer does not depend on.
'''


def normalize_cell_grid(raw, row_count, col_count, label='hover'):
    """Coerce a per-cell side grid to ``row_count x col_count`` strings.

    Returns ``(grid, problem)``. ``grid`` is the normalized grid, or None
    when there is nothing usable. ``problem`` describes a shape mismatch and
    is empty when ``raw`` was simply absent, so a caller can tell "nothing
    was supplied" from "something was supplied and is wrong" and pick its own
    policy. ``label`` names the grid in that message.

    A ``None`` cell becomes the empty string rather than the text ``"None"``:
    an empty cell carries no tooltip and no verdict, which is the whole point
    of allowing a sparse grid.
    """
    if raw is None:
        return None, ''
    if not isinstance(raw, list) or len(raw) != row_count:
        shape = len(raw) if isinstance(raw, list) else type(raw).__name__
        return None, f'{label} is {shape}x? but needs {row_count}x{col_count}'
    normalized = []
    for row in raw:
        if not isinstance(row, list) or len(row) != col_count:
            width = len(row) if isinstance(row, list) else type(row).__name__
            return None, f'{label} row is {width} wide but needs {col_count}'
        normalized.append(['' if cell is None else str(cell) for cell in row])
    return normalized, ''
