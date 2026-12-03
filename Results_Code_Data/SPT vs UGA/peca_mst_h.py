from util import *

def compute_peca_tour(graph, utility, coords, sink, targets, Lmax):
    """
    Compute PECA Tour (Procedure 1)

    Parameters
    ----------
    graph : networkx graph
    sink : source node
    targets : list of target nodes (already sorted)
    Lmax : maximum tour length
    penalty_lambda : edge penalty factor (λ >= 1)

    Returns
    -------
    (tour, target) or (None,None)
    """

    # -------------------------------------------------
    # S_fp[(target,beta)] = (forward_path, remaining)
    # -------------------------------------------------
    S_fp = {}
    best_tour = None
    best_target = None
    best_score = -1

    for p in [0, 1]:

        if p == 1 and not S_fp:
            break

        for t in targets:

            # -----------------------------------------
            # Forward search
            # -----------------------------------------
            if p == 0:

                for beta1 in [0, 0.5, 1, 1.5, 2]:

                    Pf = peca_msp(graph,
                                  utility, 
                                  coords,
                                  sink,
                                  t,
                                  Lmax,
                                  beta1)

                    if Pf is None:
                        continue

                    Lrem = Lmax - path_length(graph,Pf)

                    if Lrem <= 0:
                        continue

                    # Penalize forward path
                    pen_graph = penalize_path(graph, Pf)

                    # ---------------------------------
                    # Reverse search
                    # ---------------------------------
                    for beta2 in [0, 0.5, 1, 1.5, 2]:

                        Pr = peca_msp(pen_graph,
                                      utility, 
                                      coords,
                                      t,
                                      sink,
                                      Lrem,
                                      beta2)

                        if Pr is None:
                            continue

                        tour = Pf + Pr[1:]
                        score, _ = normalized_path_score(
                            graph,
                            tour[:-1]
                        )

                        if score > best_score:
                            best_score = score
                            best_tour = tour
                            best_target = t

                    # ---------------------------------
                    # Save forward path for later
                    # ---------------------------------
                    S_fp[(t, beta1)] = (Pf, Lrem)

            # -----------------------------------------
            # Second pass
            # Reuse stored forward paths
            # -----------------------------------------
            else:

                for beta1 in [0, 0.5, 1, 1.5, 2]:

                    key = (t, beta1)

                    if key not in S_fp:
                        continue

                    Pf, Lrem = S_fp.pop(key)

                    for beta2 in [0, 0.5, 1, 1.5, 2]:

                        Pr = peca_msp(
                                    graph,
                                    utility, 
                                    coords,
                                    t,
                                    sink,
                                    Lrem,
                                    beta2
                                    )

                        if Pr is None:
                            continue

                        tour = Pf + Pr[1:]
                        score, _ = normalized_path_score(
                            graph,
                            tour[:-1]
                        )

                        if score > best_score:
                            best_score = score
                            best_tour = tour
                            best_target = t

    return best_tour, best_target



def compute_pca_tour(graph, utility, coords, sink, targets, Lmax): 
    """
    Compute_Pca_Tour()

    Parameters
    ----------
    graph : networkx graph
    sink : sink node
    targets : ordered list of target nodes
    Lmax : maximum tour length
    penalty_lambda : edge penalty factor (λ >= 1)

    Returns
    -------
    (tour, target) or (None, None)
    """

    # ----------------------------------------------------
    # Stores forward paths that could not find a
    # disjoint reverse path during p=0
    #
    # S_fp[target] = (forward_path, remaining_distance)
    # ----------------------------------------------------
    S_fp = {}

    Pf = None
    Pr = None

    best_tour = None
    best_target = None
    best_score = -1

    for p in [0, 1]:

        if p == 1 and not S_fp:
            break

        for t in targets:

            # ----------------------------
            # First pass
            # ----------------------------
            if p == 0:

                Pf = pca_msp(graph, coords, sink, t, Lmax)

                if Pf is None:
                    continue

                Lrem = Lmax - path_length(graph,Pf)

                if Lrem <= 0:
                    continue
 
            # ----------------------------
            # Second pass
            # ----------------------------
            else:

                item = S_fp.pop(t, None)

                if item is None:
                    continue

                Pf, Lrem = item

                # IMPORTANT:
                # Original graph is used.
                # No penalty applied.

            # ----------------------------
            # Reverse search
            # ----------------------------
            if p == 0 :
                G = penalize_path(graph, Pf)
            else:
                G = graph.copy()
            Pr = pca_msp(G, coords, t, sink, Lrem)
                
            if Pr is not None:

                tour = Pf + Pr[1:]
                score, _ = normalized_path_score(
                    graph,
                    tour[:-1]
                )
                if score > best_score:
                    best_score = score
                    best_tour = tour
                    best_target = t

            # ----------------------------
            # Save forward path
            # ----------------------------
            if p == 0:

                S_fp[t] = (Pf, Lrem)

    return best_tour, best_target


def peca_mst_h(graph, utility, coords, sink, targets, Lmax,
             use_xi_ordering=True):

    C = max(utility.values()) + 1

    def Xi(t):
        return euclidean(coords[sink], coords[t]) * C + utility[t]

    # ---------------------------------------------------
    # Group targets
    # ---------------------------------------------------
    if use_xi_ordering:

        d_max = max(euclidean(coords[sink], coords[t]) for t in targets)

        group_far = []
        group_mid = []
        group_near = []

        for t in targets:

            ratio = euclidean(coords[sink], coords[t]) / d_max

            if ratio > 0.75:
                group_far.append(t)

            elif ratio >= 0.50:
                group_mid.append(t)

            else:
                group_near.append(t)

        # Xi ordering inside each group
        group_far.sort(key=Xi, reverse=True)
        group_mid.sort(key=Xi, reverse=True)
        group_near.sort(key=Xi, reverse=True)

        target_groups = [
            group_far,
            group_mid,
            group_near
        ]

    else:
        target_groups = [targets]

    # ---------------------------------------------------
    # Search one group at a time
    # ---------------------------------------------------
    for group in target_groups:

        if not group:
            continue

        # -------- Best PECA in this group --------

        peca_tour, peca_target = compute_peca_tour(
            graph,
            utility,
            coords,
            sink,
            group,
            Lmax
        )

        # -------- Best PCA in this group --------

        pca_tour, pca_target = compute_pca_tour(
            graph,
            utility,
            coords,
            sink,
            group,
            Lmax
        )

        # No feasible tour in this group
        if peca_tour is None and pca_tour is None:
            continue

        peca_score = -1
        pca_score = -1

        if peca_tour is not None:
            peca_score, _ = normalized_path_score(
                graph,
                peca_tour[:-1]
            )

        if pca_tour is not None:
            pca_score, _ = normalized_path_score(
                graph,
                pca_tour[:-1]
            )

        if peca_score >= pca_score:
            return peca_tour,peca_target,peca_score,1
        return pca_tour, pca_target,pca_score,2

    return None, None





               
