#Histogram
import matplotlib.pyplot as plt
marks=[90,95,85,99,89,90,100]
plt.hist(marks,bins=5,edgecolor='blue')
plt.title("histogram of marks")
plt.xlabel("marks")
plt.ylabel("frequency")
plt.show()