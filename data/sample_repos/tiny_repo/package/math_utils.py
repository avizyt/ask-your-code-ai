import math
from dataclasses import dataclass


@dataclass
class Circle:
    radius: float

    def area(self) -> float:
        return math.pi * self.radius**2


def add(left: int, right: int) -> int:
    return left + right


async def multiply(left: int, right: int) -> int:
    return left * right
