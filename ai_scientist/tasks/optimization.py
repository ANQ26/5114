import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
import random


@dataclass
class OptimizationProblem:
    name: str
    problem_type: str
    data: Dict[str, Any]
    optimal_value: Optional[float] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def generate_tsp_problem(n_cities: int = 20, seed: int = 42) -> OptimizationProblem:
    np.random.seed(seed)
    
    cities = np.random.rand(n_cities, 2) * 100
    
    distance_matrix = np.zeros((n_cities, n_cities))
    for i in range(n_cities):
        for j in range(n_cities):
            distance_matrix[i, j] = np.sqrt(
                (cities[i, 0] - cities[j, 0]) ** 2 + 
                (cities[i, 1] - cities[j, 1]) ** 2
            )
    
    return OptimizationProblem(
        name=f"tsp_{n_cities}cities",
        problem_type="tsp",
        data={
            "n_cities": n_cities,
            "cities": cities.tolist(),
            "distance_matrix": distance_matrix.tolist()
        },
        metadata={"seed": seed}
    )


def generate_knapsack_problem(n_items: int = 50, 
                                capacity_ratio: float = 0.5,
                                seed: int = 42) -> OptimizationProblem:
    np.random.seed(seed)
    
    values = np.random.randint(1, 100, n_items)
    weights = np.random.randint(1, 50, n_items)
    
    total_weight = np.sum(weights)
    capacity = int(total_weight * capacity_ratio)
    
    return OptimizationProblem(
        name=f"knapsack_{n_items}items",
        problem_type="knapsack",
        data={
            "n_items": n_items,
            "values": values.tolist(),
            "weights": weights.tolist(),
            "capacity": capacity
        },
        metadata={"seed": seed, "capacity_ratio": capacity_ratio}
    )


def calculate_tsp_fitness(solution: List[int], distance_matrix: np.ndarray) -> Dict[str, Any]:
    n_cities = len(distance_matrix)
    if len(solution) != n_cities:
        return {"fitness": float('-inf'), "distance": float('inf'), "valid": False}
    
    if len(set(solution)) != n_cities:
        return {"fitness": float('-inf'), "distance": float('inf'), "valid": False}
    
    total_distance = 0.0
    for i in range(n_cities):
        from_city = solution[i]
        to_city = solution[(i + 1) % n_cities]
        total_distance += distance_matrix[from_city, to_city]
    
    return {
        "fitness": -total_distance,
        "distance": float(total_distance),
        "valid": True
    }


def calculate_knapsack_fitness(solution: List[int], 
                                 values: np.ndarray, 
                                 weights: np.ndarray,
                                 capacity: int) -> Dict[str, Any]:
    n_items = len(values)
    if len(solution) != n_items:
        return {"fitness": float('-inf'), "value": 0.0, "weight": 0.0, "valid": False}
    
    solution = np.array(solution)
    if not np.all((solution == 0) | (solution == 1)):
        return {"fitness": float('-inf'), "value": 0.0, "weight": 0.0, "valid": False}
    
    total_value = np.sum(solution * values)
    total_weight = np.sum(solution * weights)
    
    if total_weight > capacity:
        penalty = (total_weight - capacity) * 10
        fitness = total_value - penalty
        valid = False
    else:
        fitness = total_value
        valid = True
    
    return {
        "fitness": float(fitness),
        "value": float(total_value),
        "weight": float(total_weight),
        "valid": valid,
        "capacity": capacity
    }


def greedy_tsp(distance_matrix: np.ndarray) -> List[int]:
    n_cities = len(distance_matrix)
    visited = [False] * n_cities
    tour = [0]
    visited[0] = True
    
    for _ in range(n_cities - 1):
        current = tour[-1]
        next_city = None
        min_dist = float('inf')
        
        for i in range(n_cities):
            if not visited[i] and distance_matrix[current, i] < min_dist:
                min_dist = distance_matrix[current, i]
                next_city = i
        
        tour.append(next_city)
        visited[next_city] = True
    
    return tour


def greedy_knapsack(values: np.ndarray, weights: np.ndarray, capacity: int) -> List[int]:
    n_items = len(values)
    ratios = values / weights
    sorted_indices = np.argsort(ratios)[::-1]
    
    solution = [0] * n_items
    remaining_capacity = capacity
    
    for idx in sorted_indices:
        if weights[idx] <= remaining_capacity:
            solution[idx] = 1
            remaining_capacity -= weights[idx]
    
    return solution


def two_opt_tsp(distance_matrix: np.ndarray, max_iterations: int = 1000) -> List[int]:
    n_cities = len(distance_matrix)
    tour = list(range(n_cities))
    random.shuffle(tour)
    
    def calculate_distance(t):
        dist = 0
        for i in range(n_cities):
            dist += distance_matrix[t[i], t[(i + 1) % n_cities]]
        return dist
    
    best_distance = calculate_distance(tour)
    improved = True
    iteration = 0
    
    while improved and iteration < max_iterations:
        improved = False
        iteration += 1
        
        for i in range(1, n_cities - 1):
            for j in range(i + 1, n_cities):
                if j - i == 1:
                    continue
                
                new_tour = tour[:i] + tour[i:j][::-1] + tour[j:]
                new_distance = calculate_distance(new_tour)
                
                if new_distance < best_distance:
                    tour = new_tour
                    best_distance = new_distance
                    improved = True
                    break
            if improved:
                break
    
    return tour


def simulated_annealing_tsp(distance_matrix: np.ndarray,
                              initial_temp: float = 1000.0,
                              cooling_rate: float = 0.995,
                              max_iterations: int = 10000) -> List[int]:
    n_cities = len(distance_matrix)
    
    current_solution = list(range(n_cities))
    random.shuffle(current_solution)
    
    def calculate_distance(t):
        dist = 0
        for i in range(n_cities):
            dist += distance_matrix[t[i], t[(i + 1) % n_cities]]
        return dist
    
    current_distance = calculate_distance(current_solution)
    best_solution = current_solution.copy()
    best_distance = current_distance
    
    temp = initial_temp
    
    for iteration in range(max_iterations):
        i, j = sorted(random.sample(range(n_cities), 2))
        new_solution = current_solution[:i] + current_solution[i:j][::-1] + current_solution[j:]
        new_distance = calculate_distance(new_solution)
        
        delta = new_distance - current_distance
        
        if delta < 0 or random.random() < np.exp(-delta / temp):
            current_solution = new_solution
            current_distance = new_distance
            
            if current_distance < best_distance:
                best_solution = current_solution.copy()
                best_distance = current_distance
        
        temp *= cooling_rate
    
    return best_solution


TSP_BENCHMARK_CODE = '''
import numpy as np
from typing import Dict, Any, List

def generate_problem():
    np.random.seed(42)
    n_cities = 20
    cities = np.random.rand(n_cities, 2) * 100
    
    distance_matrix = np.zeros((n_cities, n_cities))
    for i in range(n_cities):
        for j in range(n_cities):
            distance_matrix[i, j] = np.sqrt(
                (cities[i, 0] - cities[j, 0]) ** 2 + 
                (cities[i, 1] - cities[j, 1]) ** 2
            )
    
    return distance_matrix

def calculate_fitness(solution: List[int], distance_matrix: np.ndarray) -> Dict[str, Any]:
    n_cities = len(distance_matrix)
    if len(solution) != n_cities or len(set(solution)) != n_cities:
        return {"fitness": float('-inf'), "distance": float('inf'), "valid": False}
    
    total_distance = 0.0
    for i in range(n_cities):
        from_city = solution[i]
        to_city = solution[(i + 1) % n_cities]
        total_distance += distance_matrix[from_city, to_city]
    
    return {
        "fitness": -total_distance,
        "distance": float(total_distance),
        "valid": True
    }

def greedy_solution(distance_matrix: np.ndarray) -> List[int]:
    n_cities = len(distance_matrix)
    visited = [False] * n_cities
    tour = [0]
    visited[0] = True
    
    for _ in range(n_cities - 1):
        current = tour[-1]
        next_city = None
        min_dist = float('inf')
        
        for i in range(n_cities):
            if not visited[i] and distance_matrix[current, i] < min_dist:
                min_dist = distance_matrix[current, i]
                next_city = i
        
        tour.append(next_city)
        visited[next_city] = True
    
    return tour

def run_experiment() -> Dict[str, Any]:
    distance_matrix = generate_problem()
    
    solution = greedy_solution(distance_matrix)
    result = calculate_fitness(solution, distance_matrix)
    
    return {
        "score": result["fitness"],
        "fitness": result["fitness"],
        "distance": result["distance"],
        "valid": result["valid"],
        "solution": solution
    }

if __name__ == "__main__":
    result = run_experiment()
    print("Experiment result:", result)
'''


KNAPSACK_BENCHMARK_CODE = '''
import numpy as np
from typing import Dict, Any, List

def generate_problem():
    np.random.seed(42)
    n_items = 50
    values = np.random.randint(1, 100, n_items)
    weights = np.random.randint(1, 50, n_items)
    
    total_weight = np.sum(weights)
    capacity = int(total_weight * 0.5)
    
    return values, weights, capacity

def calculate_fitness(solution: List[int], 
                       values: np.ndarray, 
                       weights: np.ndarray,
                       capacity: int) -> Dict[str, Any]:
    n_items = len(values)
    solution = np.array(solution)
    
    if not np.all((solution == 0) | (solution == 1)):
        return {"fitness": float('-inf'), "value": 0.0, "weight": 0.0, "valid": False}
    
    total_value = np.sum(solution * values)
    total_weight = np.sum(solution * weights)
    
    if total_weight > capacity:
        penalty = (total_weight - capacity) * 10
        fitness = total_value - penalty
        valid = False
    else:
        fitness = total_value
        valid = True
    
    return {
        "fitness": float(fitness),
        "value": float(total_value),
        "weight": float(total_weight),
        "valid": valid
    }

def greedy_solution(values: np.ndarray, weights: np.ndarray, capacity: int) -> List[int]:
    n_items = len(values)
    ratios = values / weights
    sorted_indices = np.argsort(ratios)[::-1]
    
    solution = [0] * n_items
    remaining_capacity = capacity
    
    for idx in sorted_indices:
        if weights[idx] <= remaining_capacity:
            solution[idx] = 1
            remaining_capacity -= weights[idx]
    
    return solution

def run_experiment() -> Dict[str, Any]:
    values, weights, capacity = generate_problem()
    
    solution = greedy_solution(values, weights, capacity)
    result = calculate_fitness(solution, values, weights, capacity)
    
    return {
        "score": result["fitness"],
        "fitness": result["fitness"],
        "value": result["value"],
        "weight": result["weight"],
        "valid": result["valid"],
        "solution": solution
    }

if __name__ == "__main__":
    result = run_experiment()
    print("Experiment result:", result)
'''


def get_benchmark_code(problem_type: str = "tsp") -> str:
    if problem_type == "knapsack":
        return KNAPSACK_BENCHMARK_CODE.strip()
    return TSP_BENCHMARK_CODE.strip()
