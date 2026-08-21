import matplotlib.pyplot as plt
student=["x","y","z"]
marks=[10,20,30]
plt.plot(student,marks,color="blue", marker="o",linewidth=3,markersize=4 )
plt.title("student marks")
plt.xlabel("student")
plt.ylabel("marks")
plt.show()