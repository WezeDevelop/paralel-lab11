using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

class Program
{

    static double[,] A0 = {
        { 2, 3, 4 },
        { 1, 2, 1 },
        { 5, 1, 1 }
    };

    static double[] b0 = { 6, 7, 7 };

    static void Main()
    {
        int[] procList = { 2, 4, 6, 12 };
        List<string> csvLines = new List<string>();
        csvLines.Add("Кількість потоків,Час обчислень t_c (с),Час обміну даними t_mpi (с)");

        Console.WriteLine("\nВиконується паралельний метод Гауса...\n");

        foreach (int p in procList)
        {
            var (solution, tc, tm) = ParallelGauss(A0, b0, p);

            Console.WriteLine($"Кількість потоків: {p}");
            Console.WriteLine($"  Час обчислень t_c     = {tc:F6} с");
            Console.WriteLine($"  Час обміну даними t_mpi = {tm:F6} с");
            Console.WriteLine($"  Розв'язок системи: x = [{string.Join(", ", solution)}]\n");

            csvLines.Add($"{p},{tc},{tm}");
        }

        File.WriteAllLines("gauss_parallel_ukr.csv", csvLines);
        Console.WriteLine("Результати збережено у gauss_parallel_ukr.csv\n");
    }

    // ==========================================================
    //       Паралельний метод Гауса (імітація MPI)
    // ==========================================================
    public static (double[] x, double t_c, double t_mpi) ParallelGauss(
        double[,] A_in, double[] b_in, int numThreads)
    {
        int n = A_in.GetLength(0);

        // Копії матриці
        double[,] A = (double[,])A_in.Clone();
        double[] b = (double[])b_in.Clone();

        // "MPI" сховище для передачі опорних рядків
        var sharedPivots = new ConcurrentDictionary<int, (double[], double)>();

        // Час кожного потоку
        double[] computeTime = new double[numThreads];
        double[] commTime = new double[numThreads];

        // Розподіл рядків
        Dictionary<int, List<int>> ownership = new();
        for (int i = 0; i < numThreads; i++)
            ownership[i] = new List<int>();

        for (int r = 0; r < n; r++)
            ownership[r % numThreads].Add(r);

        // ---------------------------
        //      Запуск потоків
        // ---------------------------
        Parallel.For(0, numThreads, pid =>
        {
            Stopwatch compSw = new Stopwatch();
            Stopwatch commSw = new Stopwatch();

            for (int k = 0; k < n; k++)
            {
                int owner = k % numThreads;

                if (ownership[pid].Contains(k))
                {
                    commSw.Start();

                    double[] pivotRow = new double[n];
                    for (int j = 0; j < n; j++)
                        pivotRow[j] = A[k, j];

                    sharedPivots[k] = (pivotRow, b[k]);

                    commSw.Stop();
                }

                commSw.Start();
                while (!sharedPivots.ContainsKey(k))
                    Task.Delay(1).Wait();
                var (prow, pb) = sharedPivots[k];
                commSw.Stop();

                foreach (int r in ownership[pid])
                {
                    if (r > k)
                    {
                        compSw.Start();

                        double factor = A[r, k] / prow[k];
                        for (int j = k; j < n; j++)
                            A[r, j] -= factor * prow[j];

                        b[r] -= factor * pb;

                        compSw.Stop();
                    }
                }
            }

            computeTime[pid] = compSw.Elapsed.TotalSeconds;
            commTime[pid] = commSw.Elapsed.TotalSeconds;
        });

        // ---------------------------
        //   Зворотній хід
        // ---------------------------
        Stopwatch backSw = Stopwatch.StartNew();

        double[] x = new double[n];

        for (int i = n - 1; i >= 0; i--)
        {
            double sum = 0;
            for (int j = i + 1; j < n; j++)
                sum += A[i, j] * x[j];

            x[i] = (b[i] - sum) / A[i, i];
        }

        backSw.Stop();

        double totalCompute = computeTime.Sum() + backSw.Elapsed.TotalSeconds;
        double totalComm = commTime.Sum();

        return (x, totalCompute, totalComm);
    }
}
