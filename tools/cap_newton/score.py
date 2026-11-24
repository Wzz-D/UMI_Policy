"""Hold-relative score, with equal weights for both hands and both fingertips."""
WEIGHTS={'position_mm':.2,'rotation_deg':.2,'q0_mae_deg':.2,'q1_mae_deg':.2,'force0_mae_N':.1,'force1_mae_N':.1}
def score(doc):
    def ratio(table, hand, metric):
        return table['ema'][hand][metric]/max(1e-9,table['hold'][hand][metric])
    first=doc['horizons']['0.1']
    return sum(w*sum(.75*ratio(doc,s,m)+.25*ratio(first,s,m) for s in ('left','right'))/2 for m,w in WEIGHTS.items())
