import torch

class QueryBatchSampler:
    def __init__(self, queries, batch_size=1):
        if batch_size < 1:
            raise ValueError("batch_size должен быть больше 0")

        self.batch_size = batch_size
        self.index = {}

        for i, query in enumerate(queries):
            if query not in self.index:
                self.index[query] = []
            self.index[query].append(i)

        self.unique_queries = list(self.index)

    def __iter__(self):
        q_perm = torch.randperm(len(self.unique_queries))

        for i in range(0, len(q_perm), self.batch_size):
            batch = []

            for j in q_perm[i : i + self.batch_size]:
                query = self.unique_queries[int(j.item())]
                batch.extend(self.index[query])

            yield batch

    def __len__(self):
        return (
            len(self.unique_queries) + self.batch_size - 1
        ) // self.batch_size

class QueryFractionSample:
    def __init__(self):
        pass #Доделать