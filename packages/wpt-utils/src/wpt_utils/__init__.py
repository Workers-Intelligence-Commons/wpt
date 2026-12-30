"""Small helpers WPT's packages share, one submodule each:

    wpt_utils.programs   the outside programs WPT runs, with a clear error when one is missing, and the repository
                         commit
    wpt_utils.files      the sha256 of a file, the one way WPT hashes one, and a lock the operating system holds on
                         a file
    wpt_utils.parallel   how much parallel work this machine takes, measured again before each new item, and items
                         run that way with their results in the items' order
    wpt_utils.lines      the form of every printed line: its time, its level, its text
    wpt_utils.web        every web request, under the program name wpt
    wpt_utils.env        the .env file WPT reads its settings from beside the environment
    wpt_utils.device     the most capable PyTorch device on this machine, and the processor's name (imports torch)
    wpt_utils.settings   a plug-in's settings, typed from the defaults its file declares

Import the submodule you need: this package itself imports nothing, so every submodule but wpt_utils.device works
where PyTorch is not installed.
"""
