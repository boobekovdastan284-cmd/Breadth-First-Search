# -*- coding: utf-8 -*-
"""
Heuristic Search Algorithms:
- A* (A-star) Algorithm
- Greedy Best-First Search
- Hill Climbing
"""

import heapq
from collections import deque


class Graph:
    """Graph with weighted edges for heuristic search"""
    
    def __init__(self):
        self.adjacency_list = {}
        self.heuristic = {}  # Heuristic values (estimated cost to goal)
    
    def add_edge(self, u, v, weight=1, bidirectional=True):
        """Add edge between vertices with weight"""
        if u not in self.adjacency_list:
            self.adjacency_list[u] = []
        if v not in self.adjacency_list:
            self.adjacency_list[v] = []
        
        self.adjacency_list[u].append((v, weight))
        if bidirectional:
            self.adjacency_list[v].append((u, weight))
    
    def set_heuristic(self, vertex, value):
        """Set heuristic value for a vertex (h(n))"""
        self.heuristic[vertex] = value
    
    def get_heuristic(self, vertex):
        """Get heuristic value for a vertex"""
        return self.heuristic.get(vertex, 0)


def a_star(graph, start, goal):
    """
    A* (A-star) Algorithm
    
    Combines:
    - g(n): actual cost from start to current node
    - h(n): heuristic estimate from current node to goal
    - f(n) = g(n) + h(n): total estimated cost
    
    Args:
        graph: Graph object with heuristic values
        start: starting vertex
        goal: goal vertex
    
    Returns:
        Tuple (path, cost) or (None, infinity) if no path found
    """
    # Priority queue: (f_score, counter, vertex)
    # counter is used to break ties consistently
    counter = 0
    open_set = [(0, counter, start)]
    
    # Track visited nodes and their g_scores
    g_score = {start: 0}
    came_from = {}
    
    # For reconstruction of path
    closed_set = set()
    
    while open_set:
        # Get node with lowest f_score
        _, _, current = heapq.heappop(open_set)
        
        if current in closed_set:
            continue
        
        # Goal reached
        if current == goal:
            # Reconstruct path
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1], g_score[goal]
        
        closed_set.add(current)
        
        # Explore neighbors
        neighbors = graph.adjacency_list.get(current, [])
        for neighbor, weight in neighbors:
            if neighbor in closed_set:
                continue
            
            # Tentative g_score
            tentative_g = g_score[current] + weight
            
            # If this path is better than any previous one
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                
                # f(n) = g(n) + h(n)
                h = graph.get_heuristic(neighbor)
                f_score = tentative_g + h
                
                counter += 1
                heapq.heappush(open_set, (f_score, counter, neighbor))
    
    return None, float('inf')


def greedy_best_first(graph, start, goal):
    """
    Greedy Best-First Search
    
    Uses only heuristic h(n) to expand nodes.
    Faster than A* but not guaranteed to find optimal path.
    
    Args:
        graph: Graph object with heuristic values
        start: starting vertex
        goal: goal vertex
    
    Returns:
        Path as list or None if no path found
    """
    # Priority queue based on heuristic
    counter = 0
    open_set = [(graph.get_heuristic(start), counter, start)]
    
    came_from = {}
    visited = set()
    
    while open_set:
        _, _, current = heapq.heappop(open_set)
        
        if current in visited:
            continue
        
        visited.add(current)
        
        if current == goal:
            # Reconstruct path
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]
        
        neighbors = graph.adjacency_list.get(current, [])
        for neighbor, weight in neighbors:
            if neighbor not in visited:
                came_from[neighbor] = current
                counter += 1
                h = graph.get_heuristic(neighbor)
                heapq.heappush(open_set, (h, counter, neighbor))
    
    return None


def hill_climbing(graph, start, goal):
    """
    Hill Climbing Algorithm
    
    Greedy local search algorithm that always moves to the 
    neighbor with the best heuristic value.
    
    Args:
        graph: Graph object with heuristic values
        start: starting vertex
        goal: goal vertex
    
    Returns:
        Path as list or None if stuck in local minimum
    """
    current = start
    path = [current]
    
    while current != goal:
        neighbors = graph.adjacency_list.get(current, [])
        
        if not neighbors:
            return None  # Dead end
        
        # Find neighbor with lowest heuristic (greedy)
        best_neighbor = None
        best_h = graph.get_heuristic(current)
        
        for neighbor, _ in neighbors:
            h = graph.get_heuristic(neighbor)
            if h < best_h:
                best_h = h
                best_neighbor = neighbor
        
        if best_neighbor is None:
            # Local minimum reached
            return None
        
        path.append(best_neighbor)
        current = best_neighbor
    
    return path


def uniform_cost_search(graph, start, goal):
    """
    Uniform Cost Search (UCS)
    
    Like Dijkstra's algorithm - expands nodes based on 
    actual cost from start (g(n) only, no heuristics)
    
    Args:
        graph: Graph object
        start: starting vertex
        goal: goal vertex
    
    Returns:
        Tuple (path, cost) or (None, infinity)
    """
    counter = 0
    open_set = [(0, counter, start)]
    
    g_score = {start: 0}
    came_from = {}
    visited = set()
    
    while open_set:
        _, _, current = heapq.heappop(open_set)
        
        if current in visited:
            continue
        
        visited.add(current)
        
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1], g_score[goal]
        
        neighbors = graph.adjacency_list.get(current, [])
        for neighbor, weight in neighbors:
            if neighbor in visited:
                continue
            
            tentative_g = g_score[current] + weight
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                counter += 1
                heapq.heappush(open_set, (tentative_g, counter, neighbor))
    
    return None, float('inf')


# Demonstration
if __name__ == "__main__":
    # Create a weighted graph for pathfinding
    # Example: Grid-like map
    #
    #     A ---1--- B ---4--- C
    #     |         |         |
    #     2         2         1
    #     |         |         |
    #     D ---3--- E ---2--- F
    #     |         |         |
    #     4         6         3
    #     |         |         |
    #     G ---5--- H ---1--- I
    
    g = Graph()
    
    # Add edges with weights
    g.add_edge('A', 'B', 1)
    g.add_edge('B', 'C', 4)
    g.add_edge('A', 'D', 2)
    g.add_edge('B', 'E', 2)
    g.add_edge('D', 'E', 3)
    g.add_edge('C', 'F', 1)
    g.add_edge('E', 'F', 2)
    g.add_edge('D', 'G', 4)
    g.add_edge('E', 'H', 6)
    g.add_edge('F', 'I', 3)
    g.add_edge('G', 'H', 5)
    g.add_edge('H', 'I', 1)
    
    # Set heuristic values (estimated distance to goal 'I')
    # Using straight-line distance approximation
    g.set_heuristic('A', 7)
    g.set_heuristic('B', 5)
    g.set_heuristic('C', 3)
    g.set_heuristic('D', 4)
    g.set_heuristic('E', 2)
    g.set_heuristic('F', 1)
    g.set_heuristic('G', 5)
    g.set_heuristic('H', 2)
    g.set_heuristic('I', 0)
    
    start = 'A'
    goal = 'I'
    
    print(f"Heuristic values (distance to goal):")
    print(f"  {g.heuristic}")
    print()
    
    # A* Algorithm
    path, cost = a_star(g, start, goal)
    print(f"A* Algorithm:")
    print(f"  Path: {' -> '.join(path)}")
    print(f"  Cost: {cost}")
    print()
    
    # Greedy Best-First Search
    path = greedy_best_first(g, start, goal)
    print(f"Greedy Best-First Search:")
    print(f"  Path: {' -> '.join(path) if path else 'No path found'}")
    print()
    
    # Uniform Cost Search
    path, cost = uniform_cost_search(g, start, goal)
    print(f"Uniform Cost Search (Dijkstra):")
    print(f"  Path: {' -> '.join(path)}")
    print(f"  Cost: {cost}")
    print()
    
    # Hill Climbing
    path = hill_climbing(g, start, goal)
    print(f"Hill Climbing:")
    print(f"  Path: {' -> '.join(path) if path else 'Stuck in local minimum'}")
