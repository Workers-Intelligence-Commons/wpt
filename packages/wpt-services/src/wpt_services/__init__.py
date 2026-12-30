"""WPT's side of the services it asks over HTTP. No other package of WPT
speaks HTTP to them, and none imports their code.

    wpt_services.dock      what WPT asks of the dock: files, records, results, the records of runs
    wpt_services.freight   what WPT asks of the freight, and the key a request is delivered under
    wpt_services.errors    what a call to either raises (imports nothing, for a process that calls neither)
    wpt_services.names     the names the dock allows (imports nothing either)
    wpt_services.settings  DOCK, FREIGHT and their tokens
    wpt_services.remote    a call made again while its service does not answer, and for how long
    wpt_services.peers     the descriptions of the two services, and the clients generated from them
"""
