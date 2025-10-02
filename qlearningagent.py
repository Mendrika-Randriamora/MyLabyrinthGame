import numpy as np
import random
from collections import defaultdict

class QLearningAgent:
    def __init__(self, maze):
        self.maze = maze
        self.q_table = defaultdict(lambda: np.zeros(4))
        
        # Paramètres Q-Learning
        self.alpha = 0.1  # Taux d'apprentissage
        self.gamma = 0.95  # Facteur de discount
        self.epsilon = 1.0  # Taux d'exploration
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # Actions: 0=haut, 1=bas, 2=gauche, 3=droite
        self.actions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        
        # Statistiques
        self.episodes = 0
        self.total_rewards = []
    
    def get_state(self, pos):
        """Convertit la position en état"""
        return (pos[0], pos[1])
    
    def choose_action(self, state, training=True):
        """Choisit une action (exploration vs exploitation)"""
        if training and random.random() < self.epsilon:
            # Exploration: action aléatoire
            return random.randint(0, 3)
        else:
            # Exploitation: meilleure action
            return np.argmax(self.q_table[state])
    
    def get_reward(self, pos):
        """Calcule la récompense pour une position"""
        if pos == self.maze.goal:
            return 100
        return -1  # Pénalité pour chaque mouvement
    
    def train_episode(self):
        """Entraîne l'agent sur un épisode"""
        pos = list(self.maze.start)
        total_reward = 0
        steps = 0
        max_steps = 200
        
        while steps < max_steps:
            state = self.get_state(pos)
            action = self.choose_action(state)
            
            # Effectuer l'action
            dx, dy = self.actions[action]
            new_pos = [pos[0] + dx, pos[1] + dy]
            
            # Vérifier si le mouvement est valide
            if self.maze.is_valid_move(new_pos[0], new_pos[1]):
                reward = self.get_reward(tuple(new_pos))
                pos = new_pos
            else:
                reward = -10  # Pénalité pour toucher un mur
                new_pos = pos
            
            total_reward += reward
            
            # Mise à jour Q-Learning
            new_state = self.get_state(new_pos)
            current_q = self.q_table[state][action]
            max_next_q = np.max(self.q_table[new_state])
            new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
            self.q_table[state][action] = new_q
            
            steps += 1
            
            # Si on atteint le but
            if tuple(pos) == self.maze.goal:
                break
        
        # Décroissance epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episodes += 1
        self.total_rewards.append(total_reward)
        
        return total_reward
    
    def get_best_path(self):
        """Retourne le meilleur chemin trouvé par l'IA"""
        path = []
        pos = list(self.maze.start)
        steps = 0
        max_steps = 200
        
        while steps < max_steps and tuple(pos) != self.maze.goal:
            path.append(tuple(pos))
            state = self.get_state(pos)
            action = self.choose_action(state, training=False)
            
            dx, dy = self.actions[action]
            new_pos = [pos[0] + dx, pos[1] + dy]
            
            if self.maze.is_valid_move(new_pos[0], new_pos[1]):
                pos = new_pos
            
            steps += 1
        
        if tuple(pos) == self.maze.goal:
            path.append(tuple(pos))
        
        return path
