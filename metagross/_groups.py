# metagross/_groups.py
"""Bounded aggregate tables shared by the capture and viewers."""


class Groups(dict):
    """Keep the first distinct keys and one separate overflow aggregate."""

    def __init__(self, factory, limit: int = 4096):
        super().__init__()
        self._factory = factory
        self._limit = limit
        self.overflow = None

    def observe(self, key, event) -> None:
        aggregate = self.get(key)
        if aggregate is None:
            if len(self) < self._limit:
                aggregate = self[key] = self._factory()
            else:
                if self.overflow is None:
                    self.overflow = self._factory()
                    self[self._overflow_key(key)] = self.overflow
                aggregate = self.overflow
        aggregate.observe(event)

    def _overflow_key(self, key):
        # Function groups also include the file and line. Keep their
        # display name distinct even in views that omit the location.
        functions = isinstance(key, tuple)
        names = {name for name, _, _ in self} if functions else self
        label = "<other>"
        index = 2
        while label in names:
            label = f"<other {index}>"
            index += 1
        return (label, "", 0) if functions else label
