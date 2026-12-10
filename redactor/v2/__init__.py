"""RedactOR v2: person-centric De-ID.

Instead of a flat ``type -> [spans]`` dictionary (v1), v2 builds a graph of
the people in a document. Each identifying span becomes a located
:class:`Mention`, and mentions about the same individual are grouped into a
:class:`Person` whose profile (names, age, job, family details...) is built
from that evidence -- the basis for consistent anonymization later.

Independent of v1's extraction logic; shares only the LLM clients.
"""

from .model import Mention, Person, V2Result
from .offline import OfflinePersonEngine
from .pipeline import PersonDeID, V2Config
from .types import IDENTIFIER_TYPES, TYPE_NAMES

__all__ = [
    "PersonDeID",
    "V2Config",
    "V2Result",
    "Person",
    "Mention",
    "OfflinePersonEngine",
    "IDENTIFIER_TYPES",
    "TYPE_NAMES",
]
