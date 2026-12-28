"""The two services WPT calls, as it knows them: a copy of the OpenAPI
description of each (dock.yaml, freight.yaml) and the client
openapi-python-client makes from it (dock_client, freight_client).
packages/wpt-services/scripts/clients.py makes the clients again. Only
wpt_services.dock and wpt_services.freight use them."""
