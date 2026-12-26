#include <vector>
#include <algorithm>
#include <limits>
#include <utility>
#include <cstdint>
// A ragged O(N log m) table. Each row is an independent KV group.
extern "C" void exact(int n,int m,int rows,const int64_t* child,const double* cost,int64_t* selected){
  const int U=2*n-1;
  #pragma omp parallel for
  for(int h=0;h<rows;h++){
    std::vector<std::vector<double>> f(U);
    std::vector<std::vector<int>> back(U);
    for(int u=0;u<U;u++){
      int a=child[u],b=child[U+u];
      int top=u<n?1:std::min(m,int(f[a].size()+f[b].size()-2));
      f[u].assign(top+1,std::numeric_limits<double>::infinity());
      f[u][1]=cost[h*U+u];
      if(top==1)continue;
      back[u].resize(top+1);
      for(int i=1;i<int(f[a].size());i++)
        for(int j=1;j<int(f[b].size()) && i+j<=top;j++){
          double v=f[a][i]+f[b][j];
          if(v<f[u][i+j]){f[u][i+j]=v;back[u][i+j]=i;}
        }
    }
    std::vector<std::pair<int,int>> stack{{U-1,m}};
    int dst=h*m;
    while(!stack.empty()){
      auto [u,j]=stack.back();stack.pop_back();
      if(j==1){selected[dst++]=u;continue;}
      int i=back[u][j];
      stack.emplace_back(child[U+u],j-i);
      stack.emplace_back(child[u],i);
    }
  }
}
