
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

                        return Pf + Pr[1:], t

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

                        return Pf + Pr[1:], t

    return None, None


def compute_pca_tour(graph, coords, sink, targets, Lmax):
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

                return Pf + Pr[1:], t

            # ----------------------------
            # Save forward path
            # ----------------------------
            if p == 0:

                S_fp[t] = (Pf, Lrem)

    return None, None




def peca_mst(graph, utility, coords, sink, targets, Lmax,
             use_xi_ordering=True):

    """
    Predictive Energy- and Constraint-Aware Mobile Sink Tour (PECA-MST)

    Returns
    -------
    (tour, target)
        Closed sink tour satisfying Lmax if one exists.
    """

    # -------------------------------------------------------
    # Xi-based target ordering
    # -------------------------------------------------------
    if use_xi_ordering:

        C = max(utility.values()) + 1

        targets = sorted(
            targets,
            key=lambda t:
                euclidean(coords[sink], coords[t]) * C + utility[t],
            reverse=True
        )

    # -------------------------------------------------------
    # Compute tours
    # -------------------------------------------------------
    peca_tour, peca_target = compute_peca_tour(
        graph, utility, coords, sink, targets, Lmax
    )

    pca_tour, pca_target = compute_pca_tour(
        graph, coords, sink, targets, Lmax
    )

    # -------------------------------------------------------
    # Compare TULS
    # -------------------------------------------------------
    peca_score = float("-inf")
    pca_score  = float("-inf")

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

    return pca_tour,pca_target,peca_score,2




               
