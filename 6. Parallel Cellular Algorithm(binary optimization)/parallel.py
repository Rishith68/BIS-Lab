import random

# PARAMETERS
ROWS = 8
COLS = 8
LENGTH = 64
GENERATIONS = 200
PC = 0.8
PM = 1 / LENGTH


# FITNESS FUNCTION
def fitness(chromosome):
    return sum(chromosome)


# INITIALIZE POPULATION
def initialize_population():
    return [
        [
            [random.randint(0, 1) for _ in range(LENGTH)]
            for j in range(COLS)
        ]
        for i in range(ROWS)
    ]


# GET FOUR NEIGHBOURS
def get_neighbors(population, row, col):

    north = population[(row - 1) % ROWS][col]
    south = population[(row + 1) % ROWS][col]
    east = population[row][(col + 1) % COLS]
    west = population[row][(col - 1) % COLS]

    return [north, south, east, west]


# TOURNAMENT SELECTION
def tournament_selection(neighbors):

    a, b = random.sample(neighbors, 2)

    return a if fitness(a) >= fitness(b) else b


# CROSSOVER
def crossover(parent1, parent2):

    child1 = parent1[:]
    child2 = parent2[:]

    if random.random() < PC:

        p1, p2 = sorted(random.sample(range(1, LENGTH), 2))

        child1 = parent1[:p1] + parent2[p1:p2] + parent1[p2:]
        child2 = parent2[:p1] + parent1[p1:p2] + parent2[p2:]

    return child1, child2


# MUTATION
def mutation(child):

    for i in range(LENGTH):

        if random.random() < PM:
            child[i] = 1 - child[i]

    return child


# EVOLVE ONE CELL
def evolve_cell(population, row, col):

    current = population[row][col]

    neighbors = get_neighbors(population, row, col)

    parent1 = tournament_selection(neighbors)
    parent2 = tournament_selection(neighbors)

    child1, child2 = crossover(parent1, parent2)

    child1 = mutation(child1)
    child2 = mutation(child2)

    best_child = max([child1, child2], key=fitness)

    if fitness(best_child) > fitness(current):
        return best_child

    return current[:]


# MAIN CELLULAR GENETIC ALGORITHM
def parallel_cellular_ga():

    random.seed(42)

    population = initialize_population()

    for generation in range(GENERATIONS):

        # Create new population
        new_population = [
            [None for _ in range(COLS)]
            for _ in range(ROWS)
        ]

        # Process each cell
        for i in range(ROWS):
            for j in range(COLS):

                new_population[i][j] = evolve_cell(
                    population, i, j
                )

        # Synchronous update
        population = new_population

        best = max(
            [x for row in population for x in row],
            key=fitness
        )

        if (generation + 1) % 10 == 0:
            print(
                "Generation:", generation + 1,
                "Best Fitness:", fitness(best)
            )

    print("\nFINAL RESULT")
    print("Best Chromosome:", best)
    print("Best Fitness:", fitness(best))


# RUN
parallel_cellular_ga()
