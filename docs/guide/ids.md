# Nastran ID scheme

SES geometry (and the outer profile GRIDs of the BDF, which share the same IDs):

| Entity | Base | Stride |
|--------|------|--------|
| Grid points (outer) | 100 000 | 1 000 per rib |
| Grid points (inner, SES) | 200 000 | 1 000 per rib |
| Rib surfaces | 1 000 | 10 per rib |
| Spar panel surfaces | 2 000 | 10 per rib |
| Skin panel surfaces | 30 000 | 100 per rib pair |

Strides are automatically widened if the skin resolution or rib count would cause collisions.

FE model (BDF): after the outer profile GRIDs, each group gets its own
contiguous block starting at the next round boundary above the previous one
(`perfilador.fem.ids.next_block`), so ranges never overlap whatever the size:

| Group | Typical first ID |
|-------|------------------|
| Rib inner/ring GRIDs | 200 001 |
| Spanwise interpolated GRIDs | 300 001 |
| Rib / spar / skin / stringer elements | 10 001 / 20 001 / 30 001 / … |
