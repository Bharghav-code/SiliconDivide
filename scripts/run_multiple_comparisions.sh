#!/bin/sh

for i in $(seq 1 18)
do
    echo "Starting run $i..."
    
    # Replace with the path to your executable
    python3 ../validation/cpu_gpu_comparision/run_cpu_gpu_comparison.py
    
    echo "Finished run $i."
done

echo "All runs complete!"
