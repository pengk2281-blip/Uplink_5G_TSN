"""Conditional deterministic bound, not a fitted global error certificate."""
def top1_certificate(scores,bounds,legal):
    if not legal:raise ValueError('empty legal set')
    if len(scores)!=len(bounds) or any(b<0 for b in bounds):raise ValueError('invalid error bounds')
    selected=max(legal,key=lambda a:scores[a])
    safe=all(scores[selected]-bounds[selected]>scores[b]+bounds[b] for b in legal if b!=selected)
    return selected,safe

def guidance_bound(Z,Y_over_T,eX,eU):
    if any(v<0 for v in [*Z,*Y_over_T,eX,eU]):raise ValueError('negative debt/error envelope')
    return sum(Z)*eX+sum(Y_over_T)*eU

def empirical_fallback(scores,legal,envelope):
    # No exact G, true error or future input in this callable.
    if len(legal)<2:return False
    order=sorted((scores[a] for a in legal),reverse=True)
    return order[0]-order[1]<=2*envelope
