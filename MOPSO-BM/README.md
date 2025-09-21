# MOPSO-BM

This code is a Python implementation of the paper "Constructing Concise Takagi-Sugeno-Kang Fuzzy Systems via Multiobjective Particle Swarm Optimization". The paper proposes a two-phase framework of constructing concise TSK-fuzzy systems using a novel Multiobjective Particle Swarm Optimization algorithm with a Bi-Mutation strategy(MOPSO-BM).

Paper Link: https://ieeexplore.ieee.org/document/11164906
## File structure

### Main Script
- `main_MOPSO_BM.py`: This is the main script of the algorithm. 

### fuzzysys
- `Basic_TSK.py`: Sample code for constructing the TSK model in the first phase.
- `MOPSO_TSK.py`: Sample code for constructing the TSK model in the second phase.

### Problem 
- `Problem.py`: Sample code for constructing the objective functions and defining some basic functions.
- `test.py`: Sample code for testing the TSK model.

### MOPSO_BM
- `MOPSO.py`: Implements the MOPSO algorithm with a Bi-Mutation strategy. 
- `update.py`: Sample code for updating the population.
- `init.py`: Sample code for initializing the population.
- `NDsort.py`: Sample code for non-dominated sorting.
- `pareto.py`: Sample code for Pareto domination.

