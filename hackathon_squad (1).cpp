#include <bits/stdc++.h>
#include <omp.h>          
using namespace std;
int N, M;
vector<long long> S;    
vector<vector<int>> adj; 

long long best_score = 0; 
vector<bool> best_team;   

long long kernel_score = 0;

thread_local vector<int> ts_arr;   
thread_local int global_ts = 0;    

void greedy_fill(const vector<int> &order, vector<bool> &sel, vector<int> &cc)
{
    fill(sel.begin(), sel.end(), false);
    fill(cc.begin(), cc.end(), 0);
    for (int v : order)
    {
        if (cc[v] == 0)
        { // no conflict → safe to add
            sel[v] = true;
            for (int nb : adj[v])
                cc[nb]++; 
        }
    }
}

long long compute_score(const vector<bool> &sel)
{
    long long s = 0;
    for (int i = 0; i < N; i++)
        if (sel[i])
            s += S[i];
    return s;
}

void try_update_best(const vector<bool> &sel)
{
    long long s = compute_score(sel) + kernel_score; 

#pragma omp critical 
    {
        if (s > best_score) 
        {
            best_score = s;
            best_team = sel;
        }
    }
}

void add_free_nodes(vector<bool> &sel, vector<int> &cc)
{
    for (int v = 0; v < N; v++)
    {
        if (!sel[v] && cc[v] == 0)
        {
            sel[v] = true;
            for (int nb : adj[v])
                cc[nb]++;
        }
    }
}

void local_search(vector<bool> &sel, vector<int> &cc,
                  const chrono::steady_clock::time_point &t0, double limit)
{
    auto elapsed = [&]() -> double
    {
        return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    };
    add_free_nodes(sel, cc);
    try_update_best(sel);

    bool improved = true;
    while (improved && elapsed() < limit)
    {
        improved = false;

        for (int u = 0; u < N; u++)
        {
            if (!sel[u])
                continue; 
            if (elapsed() >= limit)
                break; 

            vector<int> only_u;
            only_u.reserve(adj[u].size());
            for (int v : adj[u])
            {
                if (!sel[v] && cc[v] == 1)
                    only_u.push_back(v);
            }
            if (only_u.empty())
                continue;

            sort(only_u.begin(), only_u.end(),
                 [](int a, int b)
                 { return S[a] > S[b]; });

            int cur_ts = ++global_ts; 
            vector<int> swap_in;
            long long gain = -S[u]; 

            for (int v : only_u)
            {
                if (ts_arr[v] == cur_ts)
                    continue; 
                swap_in.push_back(v);
                gain += S[v];
                for (int w : adj[v])
                    ts_arr[w] = cur_ts;
            }
            if (gain > 0)
            {
                sel[u] = false;
                for (int nb : adj[u])
                    cc[nb]--;
                for (int v : swap_in)
                {
                    sel[v] = true;
                    for (int nb : adj[v])
                        cc[nb]++;
                }
                for (int nb : adj[u])
                {
                    if (!sel[nb] && cc[nb] == 0)
                    {
                        sel[nb] = true;
                        for (int w : adj[nb])
                            cc[w]++;
                    }
                }

                improved = true;
            }
        } 
        add_free_nodes(sel, cc);
        try_update_best(sel);
    }
}
int main()
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    cin >> N >> M;

    S.resize(N);
    for (int i = 0; i < N; i++)
        cin >> S[i]; 

    adj.resize(N);
    for (int i = 0; i < M; i++)
    {
        int u, v;
        cin >> u >> v;
        u--;
        v--; 
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    vector<long long> neigh_sum(N, 0LL);
    for (int u = 0; u < N; u++)
        for (int v : adj[u])
            neigh_sum[u] += S[v]; 
    vector<bool> kern_removed(N, false);
    vector<int> kern_team_orig;
    bool kern_changed = true;
    while (kern_changed)
    {
        kern_changed = false;
        for (int u = 0; u < N; u++)
        {
            if (kern_removed[u])
                continue; 
            if (S[u] > neigh_sum[u])
            {
                kern_changed = true;
                kern_team_orig.push_back(u); 
                kern_removed[u] = true;      
                kernel_score += S[u];        
                for (int v : adj[u])
                {
                    if (kern_removed[v])
                        continue; 
                    kern_removed[v] = true; 
                    for (int w : adj[v])
                    {
                        if (!kern_removed[w])
                            neigh_sum[w] -= S[v]; 
                    }
                }
            }
        }
    }

    vector<int> orig_idx;          
    vector<int> new_idx(N, -1);    
    for (int u = 0; u < N; u++)
    {
        if (!kern_removed[u])
        {
            new_idx[u] = (int)orig_idx.size(); 
            orig_idx.push_back(u);              
        }
    }
    int newN = (int)orig_idx.size(); 
    vector<long long>    newS(newN);
    vector<vector<int>>  newAdj(newN);
    for (int ni = 0; ni < newN; ni++)
    {
        int orig = orig_idx[ni];
        newS[ni] = S[orig]; 
        for (int v : adj[orig])
            if (!kern_removed[v])
                newAdj[ni].push_back(new_idx[v]); 
    }

    N   = newN;    
    S   = newS;    
    adj = newAdj;  


    best_team.assign(N, false);
    ts_arr.assign(N, -1); 

    auto t0 = chrono::steady_clock::now();
    const double TIME_LIMIT = 275.0; 

    auto elapsed = [&]() -> double
    {
        return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    };
    vector<int> order(N);
    vector<bool> sel(N);
    vector<int> cc(N);

    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(),
         [](int a, int b)
         { return S[a] > S[b]; });

    greedy_fill(order, sel, cc);
    local_search(sel, cc, t0, TIME_LIMIT);
#pragma omp parallel 
    {
        ts_arr.assign(N, -1); 
        global_ts = 0;        
        vector<bool> t_sel(N);
        vector<int>  t_cc(N);
        vector<int>  t_order(N);
        mt19937 t_rng(
            chrono::steady_clock::now().time_since_epoch().count()
            ^ (static_cast<uint64_t>(omp_get_thread_num()) << 32) 
        );
        uniform_real_distribution<double> t_noise(0.5, 1.5); 
        while (elapsed() < TIME_LIMIT) 
        {
            vector<pair<double, int>> w(N);
            for (int i = 0; i < N; i++)
                w[i] = {(double)S[i] * t_noise(t_rng), i}; 
            sort(w.begin(), w.end(), greater<pair<double, int>>());
            for (int i = 0; i < N; i++)
                t_order[i] = w[i].second;

            greedy_fill(t_order, t_sel, t_cc);           
            local_search(t_sel, t_cc, t0, TIME_LIMIT);   
        }
    } 

    vector<int> result;
    result.reserve(kern_team_orig.size() + N);

    for (int u : kern_team_orig)
        result.push_back(u); 

    for (int i = 0; i < N; i++)
        if (best_team[i])
            result.push_back(orig_idx[i]); 

    sort(result.begin(), result.end()); 
    cout << best_score << "\n"; 
    bool first = true;
    for (int u : result) 
    {
        if (!first)
            cout << " ";
        cout << (u + 1); 
        first = false;
    }
    cout << "\n";

    return 0;
}

