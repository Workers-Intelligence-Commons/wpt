"""What works out a request and its delivery key with no freight at hand
(docs/api/freight.md, "The delivery key"). Everything else is asked of the
service, whose routes openapi.yaml describes.

    key(request)         the delivery key of a request
    canonical(request)   the request in the form the key covers
    Refused              a request that cannot run
"""

from .requests import Refused, canonical
from .requests import delivery_key as key

__all__ = ["Refused", "canonical", "key"]
