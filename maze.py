import numpy as np
import random

# Types de cellules
WALL = 1
PATH = 0

class Maze:
    def __init__(self, size):
        self.size = size
        self.maze = self.generate_maze()
        self.start = (1, 1)
        self.goal = (size - 2, size - 2)
    
    def generate_maze(self):
        """Génère un labyrinthe aléatoire avec l'algorithme de creusage récursif"""
        maze = np.ones((self.size, self.size), dtype=int)
        
        def carve(x, y):
            maze[y, x] = PATH
            directions = [(0, -2), (2, 0), (0, 2), (-2, 0)]
            random.shuffle(directions)
            
            for dx, dy in directions:
                nx, ny = x + dx, y + dy
                if 0 < nx < self.size - 1 and 0 < ny < self.size - 1 and maze[ny, nx] == WALL:
                    maze[y + dy//2, x + dx//2] = PATH
                    carve(nx, ny)
        
        carve(1, 1)
        maze[1, 1] = PATH
        maze[self.size - 2, self.size - 2] = PATH
        return maze
    
    def is_valid_move(self, x, y):
        """Vérifie si le mouvement est valide"""
        return 0 <= x < self.size and 0 <= y < self.size and self.maze[y, x] == PATH
