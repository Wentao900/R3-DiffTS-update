"""Select historical, non-overlapping reports for causal text states."""

def donor_docs(reports, numeric, origins, keys):
    # Match the number of unique reports and approximate word counts. Use only older,
    # disjoint bodies, before the current six-period retrieval window.
    docs, donor_keys = [], []
    for origin, slots in zip(origins, keys):
        ids = [int(k) for k in slots.split(",") if k]
        current = reports.loc[ids]
        pool = reports.loc[(reports.end_date < numeric.start_date.iloc[origin-6]) &
                           ~reports.fact.isin(current.fact)].drop_duplicates("fact", keep="last")
        chosen = []
        if len(pool) >= len(ids):
            for body in current.fact:
                index = (pool.words - len(body.split())).abs().idxmin()
                chosen.append(index)
                pool = pool.drop(index)
        docs.append(" ".join(reports.loc[chosen].sort_values("end_date").fact))
        donor_keys.append(",".join(map(str, chosen)))
    return docs, donor_keys
