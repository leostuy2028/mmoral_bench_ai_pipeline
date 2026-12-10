#use the same error for all three models
#a failed call never gave us an answer to score
class APICallFailed(RuntimeError):
    pass
