from enum import Enum, auto
from typing import Any

from .framework import ClientPackage as BaseClientPackage


class Actions(Enum):
    PUSH_INIT = auto()
    PUSH_UPDATE = auto()
    PULL_UPDATE = auto()


class FedsurPackage(BaseClientPackage):
    def __init__(
            self,
            cid: int,
            action: Actions,
            version: int = 0,
            data: Any = None,
    ):
        super().__init__(cid=cid, action=action)
        self.version = version
        self.data = data
