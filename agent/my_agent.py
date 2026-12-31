import numpy as np
import math
import random
from collections import deque
import time 

neighbors = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]

class UnionFind: 
    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0]*size
        self.component_size = [1]*size
    
    def find(self, i): 
     """Retorna el representante del grupo de i con compresión de caminos"""
     if self.parent[i] == i: 
        return i
     self.parent[i] = self.find(self.parent[i])  
     return self.parent[i]
      
    
    def union(self, i, j): 
        """Une los grupos de i y j. Retorna False si ya estaban unidos"""
        irep = self.find(i)
        jrep = self.find(j)

        if jrep == irep: 
            return False
        if self.rank[irep] < self.rank[jrep]: 
            self.parent[irep] = jrep 
            self.component_size[jrep] += self.component_size[irep]
        elif self.rank[jrep] < self.rank[irep]: 
            self.parent[jrep] = irep 
            self.component_size[irep] += self.component_size[jrep]
        else: 
            self.parent[jrep] = irep
            self.rank[irep] += 1 
            self.component_size[irep] += self.component_size[jrep]
        return True
    
    def connected(self, i, j): 
        """Retorna True si i y j pertenecen al mismo grupo"""
        return self.find(i) == self.find(j)
    
    def get_component_size(self, i): 
        """Retorna el tamaño del grupo en el que esta i"""
        return self.component_size[self.find(i)]    


def check_winner(board, player): 
    """
    Verifica si el jugador gano la partida utilizando Union Find.
    El jugador 1 debe conectar izquiera a derecha y el Jugador -1 arriba abajo
    En un principio lo había implementado con DFS pero es más eficiente con Union Find  
    """
    size = board.shape[0]
    uf = UnionFind(size * size + 2)
    left, right = size * size, size * size + 1
    for row in range(size): 
        for col in range(size): 
            if board[row, col] != player: 
                continue
            index = row * size + col 
            if player == 1:
                if col == 0: 
                    uf.union(index, left)
                if col == size - 1: 
                    uf.union(index, right)
            else: 
                if row == 0: 
                    uf.union(index, left)
                if row == size - 1: 
                    uf.union(index, right)
            for drow, dcol in neighbors: 
                nrow, ncol = row + drow, col + dcol
                if 0 <= nrow < size and 0 <= ncol < size and board[nrow, ncol] == player: 
                    uf.union(index, nrow * size + ncol)
    return uf.connected(left, right)

def shortest_path(board, player): 
    """
    Calcula el camino más corto para que el jugador conecte sus dos bordes, usando BFS 
    Las celdas propias tienen costo 0 mientras que las vacias tienen costo 1 para que puedan ser ocupadas
    Retorna el mínimo número de celdas vacías para ganar
    """
    size = board.shape[0]
    distance = {} 
    dq = deque()

    if player == 1: 
        for row in range(size): 
            if board[row, 0] == -player: 
                continue
            cost = 0 if board[row, 0] == player else 1
            distance[(row, 0)] = cost
            dq.appendleft((cost, row, 0)) if cost == 0 else dq.append((cost, row, 0))
        goal = lambda r,c: c == size-1
    else: 
        for col in range(size): 
            if board[0, col] == -player: 
                continue
            cost = 0 if board[0, col] == player else 1
            distance[(0, col)] = cost
            dq.appendleft((cost, 0, col)) if cost == 0 else dq.append((cost, 0, col))
        goal = lambda r,c: r == size-1
    
    while dq: 
        dist, row, col = dq.popleft()
        if dist > distance.get((row, col), float("inf")):
            continue
        if goal(row, col):
            return dist, distance
        for drow, dcol in neighbors: 
            nrow, ncol = row + drow, col + dcol 
            if not (0 <= nrow < size and 0 <= ncol < size):
                continue
            if board[nrow, ncol] == -player:
                continue
            step = 0 if board[nrow, ncol] == player else 1
            ndist = dist + step 
            if ndist < distance.get((nrow, ncol), float("inf")): 
                distance[(nrow, ncol)] = ndist
                if step == 0: 
                    dq.appendleft((ndist, nrow, ncol))
                else: 
                    dq.append((ndist, nrow, ncol))

    return float("inf"), distance


def center_move( board, empty_cells):
    """
    Retorna la celda vacía más cercana al centro del tablero
    Es utilizada como movida de apertura. El centro es estrategicamengte ventajoso en Hex porque maximiza la conectividad en todas las direcciones
    Se utiliza en action() como movimiento de apertura. 
    """
    size = board.shape[0]
    center = size // 2

    def dist_to_center(rc):
        r, c = rc
        return abs(r - center) + abs(c - center)
    
    best = min(empty_cells, key=dist_to_center)
    return best

def available_moves(player, board):
    """
    Retorna una lista de índices de celdas vacías en el tablero
    Se utiliza en continue_long_chain para iterar sobre movidas posibles
    """
    return [i for i, cell in enumerate(board.flatten()) if cell == 0]

def continue_long_chain(player, board, piece, min_length):
    """
    Busca una movida que cree o extienda una cadena de longitud >= min_length para piece
    Para cada celda vacía simula colocar la pieza en temp y usa DFS para contar la longitud de la cadena conectada. 
    Retorna el indice de la primera movida que supera min_length
    Se usa en action() para pre calcular amenazas de rivales antes del loop de scoring. 
    En un principio lo utilice en la función score_move() dos veces pero decidí ponerlo en action llamandolo solo una vez.
    """
    size = len(board)
    def dfs_chain_length(r, c, visited, temp):
        if (r, c) in visited or not (0 <= r < size and 0 <= c < size):
            return 0
        if temp[r][c] != piece:
            return 0
        visited.add((r, c))
        total = 1
        for (dr, dc) in neighbors:
            nr, nc = r + dr, c + dc
            total += dfs_chain_length(nr, nc, visited, temp)
        return total
    for move in available_moves(player, board):
        row, col = divmod(move, size)
        temp = board.copy()
        temp[row][col] = piece
        visited = set()
        length = dfs_chain_length(row, col, visited, temp)
        if length >= min_length:
            return move
    return None

def get_potential_bridges(board, player):
    """
    Retorna el conjunto de celdas vacías que forman parte de un posible puente del jugador. 
    Un puente es una conexión virtual entre dos piezas propias separadas por dos celdas vacías en diagonal. 
    Retorna un set de celdas vacías que completan o forman un bridge. 
    Se usa en score_move() para favorecer movidas que forman esos bridges propios o bloquean de los rivales.
    """
    size = board.shape[0]
    bridge_moves = set()

    directions = [
        ((-1, 0), (0, 1)),
        ((-1, 1), (1, 0)),
        ((0, -1), (1, -1))
    ]

    for r in range(size):
        for c in range(size):
            if board[r, c] != player:
                continue

            for d1, d2 in directions:
                r1, c1 = r + d1[0], c + d1[1]
                r2, c2 = r + d2[0], c + d2[1]

                if not (0 <= r1 < size and 0 <= c1 < size):
                    continue
                if not (0 <= r2 < size and 0 <= c2 < size):
                    continue 
                if board[r1, c1] == 0 and board[r2, c2] == 0:
                    bridge_moves.add((r1, c1))
                    bridge_moves.add((r2, c2))

    return bridge_moves

def score_move(board, move, opp_threat_pos = None):
    """ 
    Evalua el valor estratégico de una movida para el juagdor 1. 

    Decisiones para el score: 
     - (opp_dist - my_dist) * 4: movidas que acortan el camino y alargan el del rival son
       las que más peso tienen.
     - Bridge proprio (+3): completar un bridge es una conexión garantizada 
     - Bridge rival (+1): suma uno para bloquear la posición de cadena del rival pero 
       no es urgente dado que requiere dos movimientos y es mejor priorizar otras casillas. 
     - Amenazas (+6): bloquear la posición de cadena larga rival es urgente.
     - Vecinos (+4): conectar con cadenas propias existentes para fortalecer un camino. 
     opp_threat_pos se pre-calcula una sola vez en action() para evitar llamar
      continue_long_chain dentro del loop de scoring, lo que sería O(n²)
    """
    score = 0
    r, c = move
    temp = board.copy()
    temp[r, c] = 1

    my_dist, _ = shortest_path(temp, 1)
    opp_dist, _ = shortest_path(temp, -1)
    score += (opp_dist - my_dist) * 4 
   
    if move in get_potential_bridges(board, 1):
        score += 3

    if move in get_potential_bridges(board, -1):
        score += 1   

    if opp_threat_pos is not None and (r, c) == opp_threat_pos:
        score += 6

    neighbors_own = sum(
        1 for dr, dc in neighbors
        if 0 <= r+dr < board.shape[0] and 0 <= c+dc < board.shape[0]
        and board[r+dr, c+dc] == 1
    )
    if neighbors_own >= 2:
        score += 4
    
    return score

class Node: 
    """ 
    Nodo del árbol MCTS. Cada nodo representa un estado del juegotras una movida, 
    y almacena estadísticas para UCB1 y RAVE. 
    """
    __slots__ = ['move', 'parent', 'N', 'Q', 'N_RAVE', 'Q_RAVE', 'children', 'outcome', 'untried', 'player']

    def __init__(self, move, parent, player, untried):
        self.move = move  #movida que llevó a este nodo desde el padre
        self.parent = parent #nodo padre en el árbol
        self.player = player  #jugador que acaba de juagr en el nodo

        self.N = 0  #cantidad de veces que este nodo fue visitado 
        self.Q = 0.0 #suma de resultados obtenidos desde este nodo
        self.N_RAVE = 0 #visitas RAVE
        self.Q_RAVE = 0.0  #valor RAVE

        self.children = [] #lista de nodos hijos expandidos
        self.outcome = None #resultado si el nodo es terminal
        self.untried = list(untried) # movidas aún no exploradas desde este nodo

    def add_children(self, children: list):
        """
        Agrega una lista de nodos hijos al nodo actual
        """
        for child in children:
            self.children.append(child)

    def value(self, explore=math.sqrt(2), k=20):
      """
      Calcula el valor del nodo combinando UCB1 y RAVE con beta invertido.
      Beta invertido: UCB1 domina al principio  y RAVE toma peso cuando hay 
      suficientes simulaciones acumuladas. 
        - Beta → 0 cuando N es chico: devuelve principalmente UCB1.
        - Beta → 1 cuando N es grande: RAVE toma más peso.

      Decisión para el valor k: en un principio utilizaba k = 50 para el tablero 11x11.
      Cuando agrandé el tablero a 13x13, ese valor ya no era eficiente. Probé distintos valores
      pero me di cuenta que me convenía usar valores más chicos al que use originalmente. Con 
      k = 20, RAVE entra antes.

      """
      if self.N == 0:
          return float('inf')
    
      beta = self.N / (self.N + self.N_RAVE + 4 * k * self.N * self.N_RAVE) \
             if (self.N + self.N_RAVE) > 0 else 1.0
    
      ucb = self.Q / self.N + explore * math.sqrt(math.log(self.parent.N) / self.N)
      rave = self.Q_RAVE / self.N_RAVE if self.N_RAVE > 0 else 0.0
    
      return (1 - beta) * ucb + beta * rave
    
class ZobristHash: 
    """
    Hash de Zobrist para identificar estados del tablero eficientemente.
    
    Asigna un número aleatorio único a cada combinación (celda, jugador).
    El hash del tablero es el XOR de todos los números de las piezas presentes.
    Esto permite actualizar el hash en O(1) por movida en vez de recalcular todo.
    Se usa para la tabla de transposición: evita recalcular nodos ya visitados.
    """
    def __init__(self, size): 
        self.size = size 
        self.table = np.random.randint(1, 2**61, (size * size, 2), dtype=np.int64)
    
    def compute(self, board): 
        """Calcula el hash completo del tablero desde cero usando XOR."""
        h = np.int64(0)
        for row in range(self.size): 
            for col in range(self.size): 
                if board[row, col] == 1: 
                    h ^= self.table[row*self.size + col, 0]
                elif board[row, col] == -1: 
                    h ^= self.table[row*self.size + col, 1]
        return h
    
    def update(self, h, cell, player):
        """Actualiza el hash incrementalmente tras colocar una pieza en cell. O(1)."""
        idx = 0 if player == 1 else 1
        return h ^ self.table[cell[0] * self.size + cell[1], idx]

class MyAgent:
    """
    Agente de Hex basado en MCTS con RAVE y heurísticas de evaluación.
    
    Estrategia general en action():
     1. Apertura: jugar al centro del tablero. 
     2. Táctica inmediata: ganar o bloquear victoria rival.
     3. MCTS sobre top_k candidatos pre-filtrados por score_move,
       garantizando que las celdas críticas del camino rival siempre estén incluidas.

    El rollout usa shortest_path cada 6 pasos para dar dirección estratégica
    sin sacrificar demasiadas simulaciones en tableros 13x13 (300-1500 sims/turno).
    """
    def __init__(self):
        self.legajo = 35714
        self.time_limit = 4.5
        self.root = None
        self.transptable = {}
        self.zobrist = None
        self.reset()
  

    def select(self, node): 
        """
        Fase de selección del MCTS.
        Baja el árbol eligiendo el hijo de mayor value() hasta encontrar
        un nodo con movidas no exploradas o un nodo terminal.
        """
        while node.outcome == None and len(node.untried) == 0:
            node = max(node.children, key=lambda n: n.value())
        return node
    
    def expand(self, node, board, empty_cells, current_hash): 
        """
        Fase de expansión del MCTS.
        Elige una movida no explorada al azar, crea el nodo hijo y lo agrega al árbol.
        Si el estado ya está en la tabla de transposición, inicializa con esos valores
        para no perder información de partidas anteriores.
        """
        move = random.choice(node.untried)
        node.untried.remove(move)

        new_board = board.copy()
        new_board[move] = -node.player 
        new_empty = [m for m in empty_cells if m != move]
        new_hash = self.zobrist.update(current_hash, move, -node.player)
        
        child = Node(
            move=move,
            parent=node,
            player=-node.player,
            untried=new_empty
        )
        
        if new_hash in self.transptable:  # Reutiliza estadísticas si el estado fue visitado antes
            child.N, child.Q = self.transptable[new_hash]

        node.children.append(child)
        return child, new_board, new_empty, new_hash
    
    def rollout(self, board, empty_cells, player):
     """"
    Fase rollout del MCTS. Simula una partida desde el estado actual hasta el final.
        
    Cada 6 pasos recalcula shortest_path para guiar la simulación hacia
    celdas del camino crítico. Con probabilidad 0.6 elige la celda más
    cercana al objetivo, y con 0.4 juega al azar para mantener diversidad.
    
    En un principio, había desarrollado un heavy rollout pero me di cuenta que le puse mucha carga
    y hacía muy pocas simulaciones sin importar la cantidad de tiempo que pensaba. Esto no resultó
    ser muy eficiente asique tomé la decisión de hacerlo más random con tal de simule más juagadas. 

    Decisión: usar shortest_path cada 6 pasos en vez de cada paso
    logra un balance entre calidad y velocidad, obteniendo mas simulaciones
    por turno en tableros 13x13. En un principio siempre utilizaba shortes path pero 
    al aumentar la cantidad de celdas, tuve que ser más cuidados. También probé hacerlo 
    completamente random pero tampoco fue una buena decisión para el tablero más grande. 
    """
     b = board.copy()
     empties = list(empty_cells)
     current = player
     played = {1: set(), -1: set()}
     step = 0
     cached_path = {}

     while empties:
         move = None

         if step % 6 == 0:
             _, cached_path = shortest_path(b, current)

         if cached_path and random.random() < 0.6:
             candidates = [rc for rc in empties if rc in cached_path]
             if candidates:
                 move = min(candidates, key=lambda rc: cached_path[rc])

         if move is None:
             move = random.choice(empties)

         b[move] = current
         empties.remove(move)
         played[current].add(move)

         if check_winner(b, current):
             return current, played

         current *= -1
         step += 1

     return 0, played
    
    def backprop(self, node, result, node_hash, played):
        """
        Fase de retropropagación del MCTS.
        Propaga el resultado del rollout hacia la raíz actualizando N y Q.
        También actualiza N_RAVE y Q_RAVE de los hijos cuyos movimientos
        aparecieron en el rollout, implementando las estadísticas RAVE.
        """
        h = node_hash
        n = node

        while n is not None:
            n.N += 1
            n.Q += result if n.player == result else -result
            self.transptable[h] = (n.N, n.Q)

        
            for child in n.children:
                if child.move is None:
                    continue
                
                child_player = -n.player
                if child.move in played.get(child_player, set()):
                    child.N_RAVE += 1
                    child.Q_RAVE += result if child_player == result else -result

            if n.move is not None:
                h = self.zobrist.update(h, n.move, n.player)
            n = n.parent

    def get_state(self, node, root_board, root_empty, root_hash): 
        """
        Reconstruye el tablero correspondiente a un nodo del árbol.
        Reproduce las movidas desde la raíz hasta el nodo para obtener
        el estado exacto del tablero en ese punto del árbol de búsqueda.
        """
        moves = []
        n = node

        while n.move is not None: 
            moves.append((n.move, n.player))
            n = n.parent
        board = root_board.copy()
        empty = list(root_empty)
        h = root_hash

        for move, player in reversed(moves): 
            board[move] = player
            empty = [m for m in empty if m!= move]
            h = self.zobrist.update(h, move, player)
        return board, empty, h

    def mcts(self, board, empty_cells, top_k, size):
     """
        Loop principal de MCTS durante time_limit segundos.
        Solo considera movidas del top_k pre-filtrado por score_move,
        reduciendo el espacio de búsqueda a las candidatas más prometedoras.
        Retorna la movida del hijo con más visitas.
        """
     if self.zobrist is None:
         self.zobrist = ZobristHash(size)

     root_hash = self.zobrist.compute(board)
     self.root = Node(move=None, parent=None, player=-1, untried=top_k)
     deadline  = time.time() + self.time_limit
    

     while time.time() < deadline:
         node = self.select(self.root)
         sim_board, sim_empty, sim_hash = self.get_state(node, board, empty_cells, root_hash)

         if node.outcome is None and node.untried:
             node, sim_board, sim_empty, sim_hash = self.expand(node, sim_board, sim_empty, sim_hash)

         result, played = self.rollout(sim_board, sim_empty, -node.player)
         self.backprop(node, result, sim_hash, played)
    

     row, col = max(self.root.children, key=lambda n: n.N).move
   
     return row * size + col

    def action(self, board):
     """ 
     Punto de entrada principal. Decide la movida en este orden de prioridad:
        
        1. Apertura: jugar al centro si el tablero está casi vacío.
        2. Victoria inmediata: si existe una movida ganadora, tomarla.
        3. Bloqueo inmediato: si el rival puede ganar en un turno, bloquearlo.
        4. MCTS: evaluar candidatos con score_move y buscar la mejor movida 
    
    Decisión: Me di cuenta que le faltaba ser más defensivo. Por lo que las 3 celdas más urgentes 
    del camino rival se fuerzan en el top_k para garantizar que el MCTS siempre considere
    opciones defensivas, incluso si su score_move inicial es bajo.
    """
     size        = board.shape[0]
     empty_cells = [tuple(m) for m in zip(*np.where(board == 0))]

     if len(empty_cells) > size * size - 2:
         r, c = center_move(board, empty_cells)
         return r * size + c

     for row, col in empty_cells:
         temp = board.copy()
         temp[row, col] = 1
         if check_winner(temp, 1):
             return row * size + col

     for row, col in empty_cells:
         temp = board.copy()
         temp[row, col] = -1
         if check_winner(temp, -1):
             return row * size + col
    
     rival_dist, rival_path = shortest_path(board, -1)

     rival_critical = sorted( [rc for rc in empty_cells if rc in rival_path],
     key=lambda rc: rival_path[rc]
         )[:3] 
         
     opp_threat = continue_long_chain(1, board, -1, 2)
     opp_threat_pos = divmod(opp_threat, size) if opp_threat is not None else None

     scored = [(move, score_move(board, move, opp_threat_pos)) for move in empty_cells]
  
     scored.sort(key=lambda x: x[1], reverse=True)
     top_k = [m for m, _ in scored[:min(12, len(scored))]]
     for rc in rival_critical:
        if rc not in top_k:
            top_k.append(rc)

     return self.mcts(board, empty_cells, top_k, size)
    
  
 
    def name(self): 
        return {"nombre": "Lara", "apellido": "Royan", "legajo": self.legajo}
    
    def reset(self):
         self.transptable = {}
         self.root = None
         self.zobrist = None

