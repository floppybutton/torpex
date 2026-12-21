"""A very small stub of the `pydantic` library used only for the unit
tests in this repository.

The real *pydantic* package offers powerful data validation and settings
management.  For the purposes of the tests we only need the ability to
define models with ``BaseModel`` inheritance, optional field validation via
``Field`` and a ``json`` representation.

This stub is intentionally minimal – it does **not** implement validation,
field default factories, or any of the advanced features of the real
library.  It simply stores the supplied keyword arguments on the instance
and returns them as a dictionary when ``json`` is called.
"""

from typing import Any, Dict


class Field:
    """Placeholder for the ``pydantic.Field`` function.

    The signature accepts any arguments but ignores them – it only exists so
    the import statement in the original code works.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


class BaseModel:
    """Very small replacement for ``pydantic.BaseModel``.

    The real class performs validation and provides many helper methods.
    Here we only need the constructor to accept arbitrary keyword
    arguments and a ``json`` method that returns a JSON string.
    """

    def __init__(self, **data: Any) -> None:
        for key, value in data.items():
            setattr(self, key, value)

    def dict(self) -> Dict[str, Any]:
        # Return a plain dictionary of attributes
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def json(self) -> str:
        import json
        return json.dumps(self.dict(), sort_keys=True)

    def __repr__(self) -> str:  # pragma: no cover – trivial
        return f"{self.__class__.__name__}({self.dict()})"
