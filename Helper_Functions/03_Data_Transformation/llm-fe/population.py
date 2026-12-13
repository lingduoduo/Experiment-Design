"""Island populations, score clusters, and Boltzmann experience sampling."""
from dataclasses import dataclass, field

import numpy as np
from scipy.special import softmax


@dataclass
class FeatureProgram:
    code: str
    explanation: str
    score: float
    fold_scores: tuple
    columns: tuple
    fingerprint: str
    generation: int = -1
    parents: tuple = ()
    island: int = -1
    program_columns: tuple = ()
    features: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)


@dataclass
class IslandMemory:
    capacity: int = 50
    programs: list = field(default_factory=list)
    additions: int = 0

    @property
    def best_score(self):
        return max(program.score for program in self.programs)

    def add(self, program):
        if any(p.fingerprint == program.fingerprint for p in self.programs):
            return False
        self.programs.append(program)
        self.additions += 1
        # Bounded memory is an implementation choice; preserve the best programs.
        self.programs.sort(key=lambda p: p.score, reverse=True)
        del self.programs[self.capacity:]
        return True

    def clusters(self):
        groups = {}
        for program in self.programs:
            groups.setdefault(program.score, []).append(program)
        return groups

    def top_k(self, count):
        """The ``count`` best programs, presented in ascending fitness order."""
        return sorted(self.programs[:count], key=lambda p: p.score)

    def sample(self, count, rng, temperature=0.1, period=10000):
        """Sample score clusters with annealed Boltzmann probabilities.

        Within a selected score cluster, choose a program uniformly. Sample
        without replacement, then present parents in ascending fitness order.
        """
        remaining = list(self.programs)
        sampled = []
        tau = temperature * (1 - (len(self.programs) % period) / period)
        for _ in range(min(count, len(remaining))):
            groups = {}
            for program in remaining:
                groups.setdefault(program.score, []).append(program)
            scores = np.array(list(groups), dtype=float)
            probabilities = softmax((scores - scores.max()) / tau)
            score = float(rng.choice(scores, p=probabilities))
            cluster = groups[score]
            selected = cluster[int(rng.integers(len(cluster)))]
            remaining = [p for p in remaining if p.fingerprint != selected.fingerprint]
            sampled.append(selected)
        return sorted(sampled, key=lambda p: p.score)
