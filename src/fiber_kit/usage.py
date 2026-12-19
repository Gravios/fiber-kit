"""A wrong command line: its message on stderr and exit status 2, the code the shared command-line lexicon
(and argparse's own errors) give it; a failure while running stays exit 1 (SystemExit with a message).

    raise UsageError("fiber-x: --a and --b are mutually exclusive")

Where the parser is at hand, ap.error() does the same (and prints the usage line first)."""
import sys


class UsageError(SystemExit):
    def __init__(self, message):
        self.message = message
        print(message, file=sys.stderr)
        super().__init__(2)

    def __str__(self):
        return self.message
