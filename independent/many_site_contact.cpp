// Scattering of a lead particle which touches m sites of a hard-core magnet at once (chain --dim 1, square lattice --dim 2).
// Build: g++ -O3 -std=c++17 -o many_site_contact many_site_contact.cpp -lpthread
// Options: --m --dim --J --U --V --g --c --E --depth --inner --cycles --threads --seed --max --nmax --fac
// Lead particle touching m sites of a hard-core magnet (chain --dim 1, square lattice --dim 2).
// F = b^T M^{-1} b over all states with at least one magnon, b = g sum_{j in C} |lead 0, magnon at j>, M = H - E.
//   ball : deterministic sums on neighbourhoods of depth 0..--depth of the m seeds
//   gmc  : ball of depth --inner exact (-1: none), remainder sampled, guide = solution on ball of depth --depth
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <random>
#include <thread>
#include <complex>
#include <cstring>
#include <chrono>
using namespace std;
static int NMAX=1000; static int DIM=2, MC=1; static double J=0.75,U=1,V=0.5,g=3,E=0,CC=1.5;
static const int OFF=512, ORG=OFF*1024+OFF;
static const int DIRS[4]={1,-1,1024,-1024};
static vector<int> CS; static unordered_map<int,int> inC;
struct St{ int l; vector<int> s; };
static inline int ndir(){return DIM==1?2:4;}
static int pairs(const vector<int>&s){int p=0;for(size_t i=0;i<s.size();i++)for(size_t j=i+1;j<s.size();j++){int d=s[j]-s[i];if(d==1||d==1024)p++;}return p;}
static inline bool has(const vector<int>&s,int x){for(int y:s)if(y==x)return true;return false;}
static double diag(const St&z){double d=8.0*z.s.size()-U*pairs(z.s);if(z.l==0){int c=0;for(int x:z.s)if(inC.count(x))c++;d-=V+CC*g*c;}return d;}
template<class F> static void moves(const St&z,F f){
  if(z.l==0)f(0,1,0,sqrt(2.0)); else{ f(0,z.l+1,0,1.0); f(0,z.l-1,0,z.l==1?sqrt(2.0):1.0);}
  for(int x:z.s)for(int k=0;k<ndir();k++){int y=x+DIRS[k];if(!has(z.s,y))f(1,x,y,J);}
  if(z.l==0)for(int c:CS){ if(z.s.size()==1&&z.s[0]==c)continue; f(2,c,0,g); }
}
static St apply(const St&z,int t,int a,int b){St w=z;if(t==0)w.l=a;else if(t==1){for(int&x:w.s)if(x==a)x=b;sort(w.s.begin(),w.s.end());}
  else{auto it=find(w.s.begin(),w.s.end(),a);if(it!=w.s.end())w.s.erase(it);else{w.s.push_back(a);sort(w.s.begin(),w.s.end());}}return w;}
static string key(const St&z){string k((z.s.size()+1)*4,0);memcpy(&k[0],&z.l,4);if(!z.s.empty())memcpy(&k[4],z.s.data(),z.s.size()*4);return k;}
static void setC(){ CS.clear(); if(DIM==1){for(int j=0;j<MC;j++)CS.push_back(ORG+j);} else { vector<pair<int,int>> c; for(int x=-8;x<=8;x++)for(int y=-8;y<=8;y++)c.push_back({x*x+y*y,(y+8)*100+(x+8)}); sort(c.begin(),c.end());
    for(int j=0;j<MC;j++){int x=c[j].second%100-8,y=c[j].second/100-8;CS.push_back(ORG+x+1024*y);} } for(size_t j=0;j<CS.size();j++)inC[CS[j]]=j; }
struct Ball{ unordered_map<string,int> id; vector<St> st; vector<int> dep; vector<double> D,bv; vector<int> rp,ci; vector<double> cv; size_t n; bool full=true;
  void build(int dmax,long maxstates){ for(int c:CS){St p;p.l=0;p.s={c};id[key(p)]=st.size();st.push_back(p);dep.push_back(0);}
    for(size_t i=0;i<st.size();i++){ if(dep[i]==dmax)continue; St z=st[i];
      moves(z,[&](int t,int a,int b,double){St w=apply(z,t,a,b); if((int)w.s.size()>NMAX)return; string k=key(w); if(!id.count(k)){id[k]=st.size();st.push_back(w);dep.push_back(dep[i]+1);} });
      if((long)st.size()>maxstates){full=false;break;} }
    n=st.size(); D.resize(n); bv.assign(n,0); rp.assign(1,0);
    for(size_t i=0;i<n;i++){ St z=st[i]; D[i]=diag(z)-E; if(dep[i]==0)bv[i]=g;
      moves(z,[&](int t,int a,int b,double amp){St w=apply(z,t,a,b); auto it=id.find(key(w)); if(it!=id.end()){ci.push_back(it->second);cv.push_back(amp);} }); rp.push_back(ci.size()); } }
  // CG on states with dep<=d ; returns ok flag
  bool solve(int d,const vector<double>&rhs,vector<double>&x,int&its){ vector<double> r(n,0),q(n,0),pp(n,0),zz(n,0); double rz=0,b2=0;
    auto act=[&](const vector<double>&v,vector<double>&o){ for(size_t i=0;i<n;i++){ if(dep[i]>d){o[i]=0;continue;} double s=D[i]*v[i]; for(int k=rp[i];k<rp[i+1];k++){int j=ci[k]; if(dep[j]<=d)s-=cv[k]*v[j];} o[i]=s; } };
    act(x,q); for(size_t i=0;i<n;i++)if(dep[i]<=d){ if(D[i]<=0)return false; r[i]=rhs[i]-q[i];zz[i]=r[i]/D[i];pp[i]=zz[i];rz+=r[i]*zz[i];b2+=rhs[i]*rhs[i];}
    for(its=0;its<20000&&b2>0;its++){ double rr=0; for(size_t i=0;i<n;i++)rr+=r[i]*r[i]; if(rr<1e-26*b2)break; act(pp,q); double pq=0; for(size_t i=0;i<n;i++)pq+=pp[i]*q[i]; if(pq<=0)return false; double al=rz/pq,rz2=0;
      for(size_t i=0;i<n;i++)if(dep[i]<=d){x[i]+=al*pp[i];r[i]-=al*q[i];zz[i]=r[i]/D[i];rz2+=r[i]*zz[i];} double be=rz2/rz; rz=rz2; for(size_t i=0;i<n;i++)if(dep[i]<=d)pp[i]=zz[i]+be*pp[i]; } return true; } };
static complex<double> tof(double F){ double v=sqrt(4-E*E); return complex<double>(0,v)/complex<double>(V+F,v); }
static double now(){ return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
static void ball(int dmax,long maxstates){ double t0=now(); Ball B; B.build(dmax,maxstates); vector<long> shell(dmax+1,0); for(size_t i=0;i<B.n;i++)shell[B.dep[i]]++;
  printf("# dim=%d m=%d J=%g U=%g V=%g g=%g c=%g E=%g %s build %.1fs\n",DIM,MC,J,U,V,g,CC,E,B.full?"":"(state limit: last depth incomplete)",now()-t0);
  vector<double> x(B.n,0); long cum=0;
  for(int d=0;d<=dmax;d++){ cum+=shell[d]; int its=0; bool ok=B.solve(d,B.bv,x,its); double F=0; for(size_t i=0;i<B.n;i++)F+=B.bv[i]*x[i]; auto t=tof(F);
    printf("depth %2d states %9ld cg %4d %s F %.10f  T %.8f  time %.1fs\n",d,cum,its,ok?"ok":"NOT-POSDEF",F,norm(t),now()-t0); fflush(stdout); if(!ok)break; } }
static void gmc(int di,int dg,long ncyc,int nthr,int nb,unsigned long seed,double fac,long maxstates){ double t0=now();
  Ball B; B.build(dg,maxstates); size_t n=B.n; auto&dep=B.dep; auto&rp=B.rp; auto&ci=B.ci; auto&cv=B.cv; int its;
  vector<double> x(n,0),rv(n,0); double Fin=0; bool ok=true;
  if(di<0)rv=B.bv; else { ok=B.solve(di,B.bv,x,its); for(size_t i=0;i<n;i++)Fin+=B.bv[i]*x[i];
    for(size_t i=0;i<n;i++)if(dep[i]==di+1){ double s=0; for(int k=rp[i];k<rp[i+1];k++){int j=ci[k]; if(dep[j]<=di)s+=cv[k]*x[j];} rv[i]=s; } }
  vector<double> y(n,0); ok=ok&&B.solve(dg,rv,y,its); if(!ok){printf("NOT-POSDEF\n");return;} double tailb=0; for(size_t i=0;i<n;i++)tailb+=rv[i]*y[i];
  double sh=0; long ns=0; for(size_t i=0;i<n;i++)if(dep[i]==dg){sh+=y[i];ns++;} double psi0=fac*sh/ns; for(size_t i=0;i<n;i++)if(y[i]<psi0)y[i]=psi0;
  vector<int> src; vector<double> cum; double S0=0; for(size_t i=0;i<n;i++)if(rv[i]>0){S0+=rv[i]*y[i];src.push_back(i);cum.push_back(S0);}
  double tsetup=now()-t0;
  struct Mv{int t,a,b;double amp,ps;int ix;};
  vector<vector<double>> bins(nthr,vector<double>(nb,0)); vector<double> steps(nthr,0),vmax(nthr,0); vector<long> nmx(nthr,0);
  auto work=[&](int th){ mt19937_64 rng(seed+7919*th); uniform_real_distribution<double> u(0,1); long per=ncyc/nthr/nb; vector<Mv> mv;
    for(int ib=0;ib<nb;ib++){ double acc=0; for(long c=0;c<per;c++){
      struct Wk{St z;double pz,v;int ix;}; vector<Wk> stk; { int i0=src[lower_bound(cum.begin(),cum.end(),u(rng)*S0)-cum.begin()]; stk.push_back({B.st[i0],y[i0],S0,i0}); }
      while(!stk.empty()){ Wk wk=stk.back(); stk.pop_back(); St z=wk.z; double pz=wk.pz,v=wk.v; int ix=wk.ix;
      for(;;){ steps[th]++; double Dz=diag(z)-E; mv.clear(); double S=0; if((long)z.s.size()>nmx[th])nmx[th]=z.s.size();
        moves(z,[&](int t,int a,int b,double amp){ St w=apply(z,t,a,b); auto it=B.id.find(key(w)); int jx=it==B.id.end()?-1:it->second; double ps=jx<0?psi0:y[jx]; mv.push_back({t,a,b,amp,ps,jx}); S+=amp*ps; });
        if(ix>=0&&rv[ix]>0)acc+=v/(pz*Dz)*rv[ix]; v*=S/(pz*Dz);
        if(v<S0){ if(u(rng)*S0>=v)break; v=S0; }
        if(v>vmax[th])vmax[th]=v;
        int ncp=1; if(v>=2*S0){ ncp=(int)(v/S0); v/=ncp; }
        for(int cpy=0;cpy<ncp;cpy++){ double r2=u(rng)*S; size_t j=0; for(;j+1<mv.size();j++){ double c2=mv[j].amp*mv[j].ps; if(r2<c2)break; r2-=c2; }
          if(cpy+1<ncp)stk.push_back({apply(z,mv[j].t,mv[j].a,mv[j].b),mv[j].ps,v,mv[j].ix});
          else{ z=apply(z,mv[j].t,mv[j].a,mv[j].b); pz=mv[j].ps; ix=mv[j].ix; } } }
      } } bins[th][ib]=acc/per; } };
  vector<thread> T; for(int i=0;i<nthr;i++)T.emplace_back(work,i); for(auto&t:T)t.join();
  double mm=0,m2=0; int N=nthr*nb; for(auto&b2:bins)for(double yy:b2){mm+=yy;m2+=yy*yy;} mm/=N; double err=sqrt((m2/N-mm*mm)/(N-1));
  double stp=0,vm=0; long nm=0; for(int i=0;i<nthr;i++){stp+=steps[i];vm=max(vm,vmax[i]);nm=max(nm,nmx[i]);}
  auto t=tof(Fin+mm); double dT=fabs(norm(tof(Fin+mm+err))-norm(tof(Fin+mm-err)))/2;
  printf("hyb dim=%d m=%d J=%g U=%g V=%g g=%g E=%g inner %d guide %d (%zu states, setup %.1fs) F_in %.8f tail_in_guide %.3e | cycles %ld steps %.3g tail %.6e +- %.1e  F %.8f +- %.1e  T %.8f +- %.1e  maxv/S0 %.3g maxmagnons %ld wall %.1fs\n",DIM,MC,J,U,V,g,E,di,dg,n,tsetup,Fin,tailb,ncyc,stp,mm,err,Fin+mm,err,norm(t),dT,vm/S0,nm,now()-t0);
}
int main(int argc,char**argv){ string mode=argv[1]; int dmax=6,din=-1; long n=1000000,maxs=20000000; int thr=16; unsigned long seed=1; double fac=1;
  for(int i=2;i+1<argc;i+=2){string a=argv[i];double x=atof(argv[i+1]); if(a=="--dim")DIM=x;else if(a=="--m")MC=x;else if(a=="--c")CC=x;else if(a=="--J")J=x;else if(a=="--U")U=x;else if(a=="--V")V=x;else if(a=="--g")g=x;else if(a=="--E")E=x;else if(a=="--depth")dmax=x;else if(a=="--cycles")n=x;else if(a=="--threads")thr=x;else if(a=="--seed")seed=x;else if(a=="--max")maxs=x;else if(a=="--nmax")NMAX=x;else if(a=="--fac")fac=x;else if(a=="--inner")din=x;}
  setC(); if(mode=="ball")ball(dmax,maxs); else gmc(din,dmax,n,thr,8,seed,fac,maxs); }
