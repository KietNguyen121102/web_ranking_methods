import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import defaultdict

def normalize_rankings(rankings):
    """Convert various input formats to standard dict format"""
    normalized = []
    for ranking in rankings:
        if isinstance(ranking, dict):
            normalized.append(ranking)
        elif isinstance(ranking, list):
            normalized.append({item: i+1 for i, item in enumerate(ranking)})
        else:
            raise ValueError("Rankings must be dict or list")
    return normalized

def kendall_distance(rank1, rank2):
    common = set(rank1.keys()) & set(rank2.keys())
    dist = 0
    for i in common:
        for j in common:
            if i < j:
                if (rank1[i] < rank1[j]) != (rank2[i] < rank2[j]):
                    dist += 1
    return dist

def footrule_distance(rank1, rank2):
    common = set(rank1.keys()) & set(rank2.keys())
    dist = sum(abs(rank1[i] - rank2[i]) for i in common)
    return dist

def scaled_footrule_distance(rank1, rank2):
    common = set(rank1.keys()) & set(rank2.keys())
    n1, n2 = len(rank1), len(rank2)
    dist = sum(abs(rank1[i]/n1 - rank2[i]/n2) for i in common)
    return dist

def borda_count(rankings):
    rankings = normalize_rankings(rankings)
    scores = defaultdict(float)
    for ranking in rankings:
        n = len(ranking)
        for item, pos in ranking.items():
            scores[item] += n - pos
    sorted_items = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return {item: i+1 for i, item in enumerate(sorted_items)}

def footrule_optimal_aggregation(rankings):
    rankings = normalize_rankings(rankings)
    all_items = set()
    for ranking in rankings:
        all_items.update(ranking.keys())
    all_items = sorted(all_items)
    n = len(all_items)
    
    cost_matrix = np.zeros((n, n))
    for i, item in enumerate(all_items):
        for pos in range(n):
            cost = 0
            for ranking in rankings:
                if item in ranking:
                    cost += abs(ranking[item] - (pos + 1))
            cost_matrix[i, pos] = cost
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    result = {}
    for i, pos in zip(row_ind, col_ind):
        result[all_items[i]] = pos + 1
    return result

def scaled_footrule_aggregation(rankings):
    rankings = normalize_rankings(rankings)
    all_items = set()
    for ranking in rankings:
        all_items.update(ranking.keys())
    all_items = sorted(all_items)
    n = len(all_items)
    
    cost_matrix = np.zeros((n, n))
    for i, item in enumerate(all_items):
        for pos in range(n):
            cost = 0
            for ranking in rankings:
                if item in ranking:
                    cost += abs(ranking[item]/len(ranking) - (pos + 1)/n)
            cost_matrix[i, pos] = cost
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    result = {}
    for i, pos in zip(row_ind, col_ind):
        result[all_items[i]] = pos + 1
    return result

def markov_chain_mc1(rankings, iterations=100):
    """
    MC1: From current page P, move to a page uniformly chosen from 
    the multiset of all pages ranked higher than or equal to P
    """
    rankings = normalize_rankings(rankings)
    all_items = set()
    for ranking in rankings:
        all_items.update(ranking.keys())
    all_items = sorted(list(all_items))
    n = len(all_items)
    item_to_idx = {item: i for i, item in enumerate(all_items)}
    
    transition = np.zeros((n, n))
    
    for idx, item in enumerate(all_items):
        better_items = []
        for ranking in rankings:
            if item in ranking:
                for other_item, other_pos in ranking.items():
                    if other_pos <= ranking[item]:
                        better_items.append(other_item)
        
        if better_items:
            for bi in better_items:
                transition[idx, item_to_idx[bi]] += 1
            transition[idx, :] /= len(better_items)
        else:
            transition[idx, idx] = 1
    
    state = np.ones(n) / n
    for _ in range(iterations):
        state = state @ transition
    
    print('Transition matrix: ')
    print('Items (rows/cols):', all_items)
 
    print(transition )
    print('State: ',state)

    sorted_items = sorted(enumerate(all_items), key=lambda x: state[x[0]], reverse=True)
    return {item: i+1 for i, (_, item) in enumerate(sorted_items)}

def markov_chain_mc2(rankings, iterations=100):
    """
    MC2: From current page P, pick a ranking uniformly from all rankings 
    containing P, then pick a page uniformly from pages ranked >= P in that ranking
    """
    rankings = normalize_rankings(rankings)
    all_items = set()
    for ranking in rankings:
        all_items.update(ranking.keys())
    all_items = sorted(list(all_items))
    n = len(all_items)
    item_to_idx = {item: i for i, item in enumerate(all_items)}
    
    transition = np.zeros((n, n))
    
    for idx, item in enumerate(all_items):
        valid_rankings = [r for r in rankings if item in r]
        if not valid_rankings:
            transition[idx, idx] = 1
            continue
        
        for ranking in valid_rankings:
            better_or_equal = [other for other, pos in ranking.items() if pos <= ranking[item]]
            if better_or_equal:
                for bi in better_or_equal:
                    transition[idx, item_to_idx[bi]] += 1.0 / len(better_or_equal)
        
        row_sum = transition[idx, :].sum()
        if row_sum > 0:
            transition[idx, :] /= row_sum
        else:
            transition[idx, idx] = 1
    
    state = np.ones(n) / n
    for _ in range(iterations):
        state = state @ transition
    
    print('Transition matrix: ')
    print('Items (rows/cols):', all_items)
 
    print(transition )
    print('State: ',state)

    sorted_items = sorted(enumerate(all_items), key=lambda x: state[x[0]], reverse=True)
    return {item: i+1 for i, (_, item) in enumerate(sorted_items)}

def markov_chain_mc3(rankings, iterations=100):
    """
    MC3: From current page P, pick a ranking uniformly from all rankings containing P,
    then uniformly pick a page Q ranked by that ranking. If Q ranked better than P, go to Q, else stay.
    """
    rankings = normalize_rankings(rankings)
    all_items = set()
    for ranking in rankings:
        all_items.update(ranking.keys())
    all_items = sorted(list(all_items))
    n = len(all_items)
    item_to_idx = {item: i for i, item in enumerate(all_items)}
    
    transition = np.zeros((n, n))
    
    for idx, item in enumerate(all_items):
        valid_rankings = [r for r in rankings if item in r]
        if not valid_rankings:
            transition[idx, idx] = 1
            continue
        
        for ranking in valid_rankings:
            ranked_items = list(ranking.keys())
            for other_item in ranked_items:
                if ranking[other_item] < ranking[item]:
                    transition[idx, item_to_idx[other_item]] += 1.0 / len(ranked_items)
                elif other_item == item:
                    transition[idx, idx] += 1.0 / len(ranked_items)
            
            worse_count = sum(1 for other in ranked_items if ranking[other] > ranking[item])
            if worse_count > 0:
                transition[idx, idx] += worse_count / len(ranked_items)
        
        row_sum = transition[idx, :].sum()
        if row_sum > 0:
            transition[idx, :] /= row_sum
        else:
            transition[idx, idx] = 1
    
    state = np.ones(n) / n
    for _ in range(iterations):
        state = state @ transition
    
    print('Transition matrix: ') 
    print('Items (rows/cols):', all_items)

    print(transition )
    print('State: ',state)
    
    sorted_items = sorted(enumerate(all_items), key=lambda x: state[x[0]], reverse=True)
    return {item: i+1 for i, (_, item) in enumerate(sorted_items)}

def markov_chain_mc4(rankings, iterations=100):
    """
    MC4: From current page P, pick a page Q uniformly from all pages.
    If Q beats P in majority of rankings that ranked both, go to Q, else stay.
    """
    rankings = normalize_rankings(rankings)
    all_items = set()
    for ranking in rankings:
        all_items.update(ranking.keys())
    all_items = sorted(list(all_items))
    n = len(all_items)
    item_to_idx = {item: i for i, item in enumerate(all_items)}
    
    transition = np.zeros((n, n))
    
    for idx, item in enumerate(all_items):
        for other_idx, other_item in enumerate(all_items):
            votes_for_other = 0
            total_votes = 0
            
            for ranking in rankings:
                if item in ranking and other_item in ranking:
                    total_votes += 1
                    if ranking[other_item] < ranking[item]:
                        votes_for_other += 1
            
            if total_votes > 0:
                if votes_for_other > total_votes / 2:
                    transition[idx, other_idx] = 1.0 / n
                elif item == other_item:
                    transition[idx, idx] += 1.0 / n
                else:
                    transition[idx, idx] += 1.0 / n
            elif item == other_item:
                transition[idx, idx] += 1.0 / n
            else:
                transition[idx, idx] += 1.0 / n
    
    row_sums = transition.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    transition = transition / row_sums
    
    state = np.ones(n) / n
    for _ in range(iterations):
        state = state @ transition
    
    print('Transition matrix: ') 
    print('Items (rows/cols):', all_items)

    print(transition )
    print('State: ',state)

    sorted_items = sorted(enumerate(all_items), key=lambda x: state[x[0]], reverse=True)
    return {item: i+1 for i, (_, item) in enumerate(sorted_items)}

def local_kemenization(aggregation, rankings):
    rankings = normalize_rankings(rankings)
    items = sorted(aggregation.keys(), key=lambda x: aggregation[x])
    n = len(items)
    result = list(items)
    
    changed = True
    while changed:
        changed = False
        for i in range(n - 1):
            item1, item2 = result[i], result[i + 1]
            votes_for_swap = 0
            total_votes = 0
            
            for ranking in rankings:
                if item1 in ranking and item2 in ranking:
                    total_votes += 1
                    if ranking[item2] < ranking[item1]:
                        votes_for_swap += 1
            
            if total_votes > 0 and votes_for_swap > total_votes / 2:
                result[i], result[i + 1] = result[i + 1], result[i]
                changed = True
    
    return {item: i+1 for i, item in enumerate(result)}


if __name__ == "__main__":
    # Example 1: Dict format 
    rankings_dict = [
        {'A': 1, 'B': 2, 'C': 3, 'D': 4},
        {'B': 1, 'D': 2, 'A': 3, 'C': 4},
        {'A': 1, 'C': 2, 'B': 3, 'D': 4},
    ]
    
    # Example 2: List format 
    rankings_list = [
        ['A', 'B', 'C', 'D'],
        ['B', 'D', 'A', 'C'],
        ['A', 'C', 'B', 'D'],
    ]
    
    # Example 3: Partial rankings
    rankings_partial = [
        {'A': 1, 'B': 2, 'C': 3},
        {'B': 1, 'D': 2, 'A': 3},
        {'A': 1, 'C': 2, 'B': 3},
    ]
    
   
    
    print("\nTesting all MC methods with list input:")
    print("MC1:", markov_chain_mc1(rankings_list))
    print("MC2:", markov_chain_mc2(rankings_list))
    print("MC3:", markov_chain_mc3(rankings_list))
    print("MC4:", markov_chain_mc4(rankings_list))
    
    print("\nTesting with partial rankings:")
    print("MC1:", markov_chain_mc1(rankings_partial))
    print("MC2:", markov_chain_mc2(rankings_partial))
    print("MC3:", markov_chain_mc3(rankings_partial))
    print("MC4:", markov_chain_mc4(rankings_partial))
    
    print("\nTesting other methods:")
    print("Borda:", borda_count(rankings_dict))
    print("SFO:", scaled_footrule_aggregation(rankings_partial))
    
    print("\nWith Local Kemenization:")
    initial = borda_count(rankings_dict)
    final = local_kemenization(initial, rankings_dict)
    print(f"Initial: {initial}")
    print(f"After LK: {final}")