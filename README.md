# Hex MCTS Agent

AI agent for the game of Hex on a 13×13 board, using Monte Carlo Tree Search (MCTS) with RAVE.

## How it works

- **MCTS:** builds a search tree from simulated games and picks moves based on their results.
- **RAVE (Rapid Action Value Estimation):** shares move statistics across simulations to get useful estimates sooner.

## Scope

This repository contains only my agent. The board and game environment were not developed by me and are not included, so the agent needs them to run.

## Files

- `my_agent.py`: agent implementation.
