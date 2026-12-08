"""Show HR what the question log has collected: questions the handbook does not answer yet, and attack attempts.

    python report.py                    # reads data/questions.db (filled by ask.py)
    python report.py path/to/other.db
"""
from assistant.query_log import main

if __name__ == "__main__":
    main()
