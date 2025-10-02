import pygame
import numpy as np
from maze import Maze
from qlearningagent import QLearningAgent

# Initialisation de Pygame
pygame.init()

# Constantes
CELL_SIZE = 20
MAZE_SIZE = 25
WIDTH = MAZE_SIZE * CELL_SIZE
HEIGHT = MAZE_SIZE * CELL_SIZE + 100  # Espace pour les infos

# Couleurs
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 100, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
GRAY = (128, 128, 128)
YELLOW = (255, 255, 0)

# Types de cellules
WALL = 1
PATH = 0


class Game:
    def __init__(self):
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Labyrinthe - IA par Renforcement")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 20)
        
        self.maze = Maze(MAZE_SIZE)
        self.agent = QLearningAgent(self.maze)
        
        self.player_pos = list(self.maze.start)
        self.mode = "manual"  # "manual" ou "ai"
        self.training = False
        self.ai_path = []
        self.ai_step = 0
        self.success = False
    
    def draw_maze(self):
        """Dessine le labyrinthe"""
        for y in range(self.maze.size):
            for x in range(self.maze.size):
                rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                if self.maze.maze[y, x] == WALL:
                    pygame.draw.rect(self.screen, BLACK, rect)
                else:
                    pygame.draw.rect(self.screen, WHITE, rect)
                pygame.draw.rect(self.screen, GRAY, rect, 1)
        
        # Dessiner le but
        goal_rect = pygame.Rect(
            self.maze.goal[0] * CELL_SIZE + 5,
            self.maze.goal[1] * CELL_SIZE + 5,
            CELL_SIZE - 10, CELL_SIZE - 10
        )
        pygame.draw.rect(self.screen, GREEN, goal_rect)
        
        # Dessiner le joueur
        player_rect = pygame.Rect(
            self.player_pos[0] * CELL_SIZE + 8,
            self.player_pos[1] * CELL_SIZE + 8,
            CELL_SIZE - 16, CELL_SIZE - 16
        )
        color = YELLOW if self.mode == "ai" else BLUE
        pygame.draw.circle(self.screen, color, player_rect.center, CELL_SIZE // 3)
        
        # Message de succès
        if self.success:
            text = self.font.render("OBJECTIF ATTEINT!", True, GREEN)
            self.screen.blit(text, (WIDTH // 2 - 100, MAZE_SIZE * CELL_SIZE + 10))
    
    def draw_info(self):
        """Dessine les informations et contrôles"""
        y_offset = MAZE_SIZE * CELL_SIZE + 40
        
        # Mode actuel
        mode_text = f"Mode: {'IA' if self.mode == 'ai' else 'MANUEL'}"
        text = self.small_font.render(mode_text, True, BLACK)
        self.screen.blit(text, (10, y_offset))
        
        # Statistiques de l'IA
        if self.agent.episodes > 0:
            episodes_text = f"Episodes: {self.agent.episodes}"
            text = self.small_font.render(episodes_text, True, BLACK)
            self.screen.blit(text, (10, y_offset + 25))
            
            avg_reward = np.mean(self.agent.total_rewards[-100:]) if self.agent.total_rewards else 0
            reward_text = f"Récompense moy.: {avg_reward:.1f}"
            text = self.small_font.render(reward_text, True, BLACK)
            self.screen.blit(text, (10, y_offset + 45))
        
        # Instructions
        instructions = [
            "T: Entraîner l'IA",
            "D: Démonstration IA",
            "M: Mode manuel",
            "R: Nouveau labyrinthe"
        ]
        x_offset = 300
        for i, instruction in enumerate(instructions):
            text = self.small_font.render(instruction, True, BLACK)
            self.screen.blit(text, (x_offset, y_offset + i * 20))
    
    def handle_input(self):
        """Gère les entrées clavier"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            if event.type == pygame.KEYDOWN:
                # Commandes de jeu
                if event.key == pygame.K_t:
                    self.training = not self.training
                elif event.key == pygame.K_d:
                    self.demonstrate_ai()
                elif event.key == pygame.K_m:
                    self.mode = "manual"
                    self.player_pos = list(self.maze.start)
                    self.success = False
                elif event.key == pygame.K_r:
                    self.reset_game()
                
                # Mouvements manuels
                if self.mode == "manual":
                    dx, dy = 0, 0
                    if event.key == pygame.K_UP:
                        dy = -1
                    elif event.key == pygame.K_DOWN:
                        dy = 1
                    elif event.key == pygame.K_LEFT:
                        dx = -1
                    elif event.key == pygame.K_RIGHT:
                        dx = 1
                    
                    new_x = self.player_pos[0] + dx
                    new_y = self.player_pos[1] + dy
                    
                    if self.maze.is_valid_move(new_x, new_y):
                        self.player_pos = [new_x, new_y]
                        if tuple(self.player_pos) == self.maze.goal:
                            self.success = True
        
        return True
    
    def demonstrate_ai(self):
        """Démonstration de l'IA"""
        self.mode = "ai"
        self.ai_path = self.agent.get_best_path()
        self.ai_step = 0
        self.player_pos = list(self.maze.start)
        self.success = False
    
    def reset_game(self):
        """Réinitialise le jeu avec un nouveau labyrinthe"""
        self.maze = Maze(MAZE_SIZE)
        self.agent = QLearningAgent(self.maze)
        self.player_pos = list(self.maze.start)
        self.mode = "manual"
        self.training = False
        self.success = False
    
    def update(self):
        """Met à jour l'état du jeu"""
        # Entraînement de l'IA
        if self.training:
            for _ in range(10):  # 10 épisodes par frame
                self.agent.train_episode()
        
        # Animation de la démonstration IA
        if self.mode == "ai" and self.ai_path and self.ai_step < len(self.ai_path):
            if pygame.time.get_ticks() % 200 < 20:  # Tous les 200ms
                self.player_pos = list(self.ai_path[self.ai_step])
                self.ai_step += 1
                if tuple(self.player_pos) == self.maze.goal:
                    self.success = True
    
    def run(self):
        """Boucle principale du jeu"""
        running = True
        while running:
            self.screen.fill(WHITE)
            
            running = self.handle_input()
            self.update()
            
            self.draw_maze()
            self.draw_info()
            
            pygame.display.flip()
            self.clock.tick(60)
        
        pygame.quit()