import csv
from itertools import islice

LIMIT = 1000000

with open("positions_10m.csv", newline="") as source:
    reader = csv.reader(source)

    with open("positions_1m.csv", "w", newline="") as output:
        writer = csv.writer(output)

        writer.writerow(next(reader))
        writer.writerows(islice(reader, LIMIT))

print("Finished saving subset.")