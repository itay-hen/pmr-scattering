// Fixed-source elastic scattering for the edge and ring targets. See SCATTER.md.
// The Hamiltonian, displacement grouping and all Markov updates use native uPMR.
#pragma once
#include <array>

namespace scatter {
using Vec = std::array<double,3>;
using Mat = std::array<Vec,3>;
struct Chain {
    Model m;
    int L, radius;
    double u,V,E,g,hop,three;
    bool ring, pair_limit=false;
    double scale(int i) const { return ring && i ? std::sqrt(2.) : 1.; }
    int distance(int i) const { return ring ? std::min(i,L-i) : i+1; }
    // At the bulk contact retain {0}, {+/-1}, {0,+/-1}. Work in the
    // reflection-even subspace on J, keeping the full Q graph.
    std::vector<int> source(int a,bool mirror=false) const {
        std::vector<int> z(m.nc);
        z[0]=(a+1)&1;
        z[mirror?L-1:1]=(a+1)>>1;
        return z;
    }
    void ring_model() {
        // Uniform qubit chain, local probe -V-g X_0-(3g/2)n_0 in label variables.
        // Schur test for M >= 0.1: bound on the two half-lead surface terms
        // and two possible spectator costs, rounded conservatively.
        if(L<7 || radius<2 || !(u>=0 && u<=6.5 && hop>0 && hop<=1 &&
             E>=-1.95 && E<=1.95 && g>0 && g<=4 && std::abs(V)<=10))
            die("bulk range: L>=7, 0<=U<=6.5, 0<hop<=1, |E|<=1.95, 0<g<=4, |V|<=10");
        const double p=8-2*hop, x=p-E-.1;
        const double shift=V+E+.1+4/(x+std::sqrt(x*x-4));
        for(int adjacent:{0,1}) {
            const double a=p+1.5*adjacent-shift;
            const double b=(adjacent?p+3:2*p)-1.5*g-shift;
            if(!(a>1.e-9 && b>1.e-9 && a*b>g*g+1.e-8))
                die("bulk virtual gap test inconclusive for these parameters");
        }
        if(!(three>=0 && three<=16)) die("expected three-body repulsion in [0,16]");
        m.comps.assign(L,Comp{'S',2,0,.5});
        m.comps.push_back(Comp{'S',radius+1,0,radius*.5});
        for(int i=0;i<L;++i) {
            int j=(i+1)%L;
            term(8,{{O_KET,i,1,1}},"gap");
            term(-u,{{O_KET,i,1,1},{O_KET,j,1,1}},"attraction");
            term(three,{{O_KET,i,1,1},{O_KET,j,1,1},{O_KET,(i+2)%L,1,1}},"triplet");
            for(int b:{0,1})
                term(-hop,{{O_KET,i,b,1-b},{O_KET,j,1-b,b}},"exchange");
        }
        term(-1.5*g,{{O_KET,L,0,0},{O_KET,0,1,1}},"local");
    }
    // Each input term is a matrix unit on one local window in little-endian order.
    void term(double h, std::vector<Elem> ops, const char* tag) {
        if (h) m.rawH.push_back({h,ops,tag});
    }
    void block(int i,int k,int x,int y,double h,const char* tag) {
        std::vector<Elem> ops;
        for(int b=0;b<k;++b) ops.push_back({O_KET,i+b,(x>>b)&1,(y>>b)&1});
        term(h,ops,tag);
    }
    Chain(int l,int r,double interaction,double potential,double energy,double coupling,bool bulk=false,double hopping=.75,double w=0):
        L(l),radius(r),u(interaction),V(potential),E(energy),g(coupling),hop(hopping),three(w),ring(bulk) {
        if(ring) ring_model();
        else edge_model();
        lead();
        m.finalize();
    }
    void edge_model() {
        if(L<4 || radius<2 || !(u>=0 && u<=1 && g>=0 && g<=2.5 &&
            E>-2 && E<=-1.8 && std::isfinite(V) && V<=3))
            die("certified domain: L>=4, radius>=2, 0<=u<=1, 0<=g<=2.5, -2<E<=-1.8, V<=3");
        m.comps.assign(L,Comp{'S',2,0,.5});
        m.comps.push_back(Comp{'S',radius+1,0,radius*.5});
        const double c=.3, d=std::sqrt(1-c*c), a=1+c*c, omega=8;
        for(int i=0;i<L-1;++i) {
            double left=i==0?d:1, scale=omega*(i==0?.25:1);
            block(i,2,1,1,scale*left*left,"parent");
            block(i,2,2,2,scale*c*c,"parent");
            for(int x:{1,2}) block(i,2,x,3-x,-scale*c*left,"parent");
            block(i,2,3,3,scale*(i==0?1:a),"parent");
            // Intersection of ranges of consecutive conditional projectors.
            double attraction=-omega*(i==0?u:i==1?0:.05);
            if(i==L-2) block(i,2,3,3,attraction,"pair");
            else if(attraction) {
                const int states[]={3,5,6};
                double w[]={left,-left*c,c*c};
                double norm=left*left*a+c*c*c*c;
                for(int x=0;x<3;++x) for(int y=0;y<3;++y)
                    block(i,3,states[x],states[y],attraction*w[x]*w[y]/norm,"pair");
                block(i,3,7,7,attraction,"pair");
            }
        }
        block(L-1,1,1,1,omega,"end");
    }
    void lead() {
        // Even radial combination of the virtual leads. The elastic lead stays infinite.
        for(int x=0;x<radius;++x) {
            double h=x?-1:-std::sqrt(2.);
            term(h,{{O_KET,L,x,x+1}},"lead");
            term(h,{{O_KET,L,x+1,x}},"lead");
        }
        term(-V,{{O_KET,L,0,0}},"gate");
        term(-g,{{O_KET,L,0,0},{O_X,0}},"flip");
    }
    // -3 = explicitly projected away for a comparison bound, -2 = elastic lead, -1 = virtual, 0..2 = retained excited contacts.
    int sector(const int* z) const {
        if(ring) {
            if(pair_limit) {
                int n=0;
                for(int i=0;i<L;++i) if((n+=z[i])>2) return -3;
            }
            for(int i=2;i<L-1;++i) if(z[i]) return -1;
            int sides=z[1]+z[L-1];
            if(sides==2) return -1;
            int mask=z[0]+2*sides;
            return !mask?-2:z[L]?-1:mask-1;
        }
        for(int i=2;i<L;++i) if(z[i]) return -1;
        int mask=z[0]+2*z[1];
        return !mask?-2:z[L]?-1:mask-1;
    }
};
struct Row {
    struct Edge { int label; double weight; Row* next=nullptr; };
    std::vector<int> z;
    std::vector<Edge> edges;
    double diag=0,sum=0;
    Vec back{},tail{},temp{};
};
struct Kernel {
    Chain& h;
    Model& m;
    std::map<std::vector<int>,Row> cache;
    std::array<Row*,3> src;
    Mat bare{},short_sum{};
    int max_site=0;
    Row& row(const int* z) {
        std::vector<int> key(z,z+m.nc);
        auto it=cache.try_emplace(key);
        Row& r=it.first->second;
        if(!it.second) return r;
        r.z=key;
        r.diag=m.E(z);
        for(int j=0;j<h.L;++j) if(z[j]) max_site=std::max(max_site,h.distance(j));
        if(h.sector(z)==-1 && !(r.diag>h.E)) die("nonpositive denominator");
        for(int t=0;t<(int)m.labels.size();++t) {
            auto amp=-m.amp(t,z);
            if(amp==0.) continue;
            if(amp.imag()!=0 || amp.real()<0) die("nonpositive-walk certificate violated");
            double w=amp.real();
            m.apply(t,key.data());
            int b=h.sector(key.data());
            m.apply(m.labels[t].inv,key.data());
            if(b>=0) r.back[b]+=w/h.scale(b);
            if(b==-1) { r.edges.push_back({t,w}); r.sum+=w; }
        }
        r.tail=r.back;
        return r;
    }
    Row& neighbor(Row& r,Row::Edge& e) {
        if(!e.next) {
            auto z=r.z;
            m.apply(e.label,z.data());
            e.next=&row(z.data());
        }
        return *e.next;
    }
    Vec advance(Row& r) {
        Vec f{};
        for(auto& e:r.edges) {
            Row& j=neighbor(r,e);
            for(int b=0;b<3;++b) f[b]+=e.weight*j.tail[b]/(j.diag-h.E);
        }
        return f;
    }
    void seed_rows() {
        for(auto p:src) for(auto& e:p->edges) neighbor(*p,e);
        if(h.ring) for(int i:{1,2}) {
            Row& p=row(h.source(i,true).data());
            for(auto& e:p.edges) neighbor(p,e);
        }
    }
    Kernel(Chain& chain,int depth):h(chain),m(chain.m) {
        for(int a=0;a<3;++a) {
            auto z=h.source(a);
            src[a]=&row(z.data());
            bare[a]=src[a]->back;
            for(auto& val:bare[a]) val*=h.scale(a);
            bare[a][a]=h.E-src[a]->diag;
        }
        // Exact terminal contraction: f_0=B, f_{j+1}=C D^{-1} f_j.
        // Only rows within j+1 steps of a retained state can support f_j.
        if(!depth) return;
        seed_rows();
        for(int k=0;k<depth;++k) {
            for(int a=0;a<3;++a) {
                Vec v=advance(*src[a]);
                for(int b=0;b<3;++b) short_sum[a][b]+=h.scale(a)*v[b];
            }
            std::vector<Row*> active;
            for(auto& kv:cache) if(h.sector(kv.second.z.data())==-1) active.push_back(&kv.second);
            for(auto p:active) for(auto& e:p->edges) neighbor(*p,e);
            // Scatter to the next shell using Hermiticity; no paths are truncated.
            for(auto p:active) for(auto& e:p->edges) for(int b=0;b<3;++b)
                e.next->temp[b]+=e.weight*p->tail[b]/(p->diag-h.E);
            for(auto& kv:cache) {
                Row& r=kv.second;
                r.tail=r.temp; r.temp={};
            }
        }
    }
};
struct Result { cplx t; double det,cof; };
Result match(const Chain& h,const Mat& bare,const Mat& sigma) {
    Mat A=bare;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) A[i][j]+=.5*(sigma[i][j]+sigma[j][i]);
    double cof=A[1][1]*A[2][2]-A[1][2]*A[2][1];
    double det=A[0][0]*cof-A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])
              +A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);
    cplx iv(0,std::sqrt(4-h.E*h.E));
    cplx t=iv*det/((iv+h.V)*det-h.g*h.g*cof);
    if(h.g==0) t=iv/(iv+h.V);
    if(!std::isfinite(std::abs(t))) die("singular matching");
    return {t,det,cof};
}
// Optional deterministic check on a finite graph ball, using the same compiled
// uPMR rows. A residual on the next shell also tests both omitted infinite tails.
static int verify_ball(Kernel& k,int depth) {
    // Short rings are permitted for tests against ED of that same finite ring only.
    if(depth<1 || k.h.radius<=depth+1 || (k.h.L<=2*depth+6 && (!k.h.ring || has("--witness"))))
        die("ball test needs radius > depth+1 and length > 2*depth+6");
    std::vector<Row*> active, shell;
    k.seed_rows();
    for(int j=0;j<depth;++j) {
        active.clear();
        for(auto& kv:k.cache) if(k.h.sector(kv.second.z.data())==-1) active.push_back(&kv.second);
        for(auto p:active) for(auto& e:p->edges) k.neighbor(*p,e);
    }
    for(auto& kv:k.cache) if(k.h.sector(kv.second.z.data())==-1) {
        shell.push_back(&kv.second);
        kv.second.tail={};
    }
    // X is supported only on active. For the last iteration scatter M X
    // to the entire shell so the residual includes every omitted direction.
    int it=0;
    for(;it<1000;++it) {
        double change=0;
        for(auto p:active) {
            Vec b=p->back;
            for(auto& e:p->edges) for(int j=0;j<3;++j) b[j]+=e.weight*e.next->tail[j];
            for(int j=0;j<3;++j) {
                p->temp[j]=b[j]/(p->diag-k.h.E);
                change=std::max(change,std::abs(p->temp[j]-p->tail[j]));
            }
        }
        for(auto p:active) p->tail=p->temp;
        if(change<1.e-15) break;
    }
    for(auto p:shell) for(int j=0;j<3;++j) p->temp[j]=p->back[j]-(p->diag-k.h.E)*p->tail[j];
    for(auto p:active) for(auto& e:p->edges) for(int j=0;j<3;++j)
        e.next->temp[j]+=e.weight*p->tail[j];
    // Optional fixed-point witness. Include every neighbor of the active set.
    // The independent integer check treats X as trial vectors, with no solver tolerance.
    if(has("--witness")) {
        std::ofstream out(arg("--witness",""));
        if(!out) die("cannot create witness file");
        std::ofstream states(std::string(arg("--witness",""))+".states");
        for (auto p:shell) {
            for (int i=0;i<k.h.L;++i) states << p->z[i];
            states << " " << p->z[k.h.L] << "\n";
        }
        if(!states) die("state export failed");
        std::map<Row*,size_t> ids;
        for(size_t i=0;i<shell.size();++i) ids[shell[i]]=i;
        auto put=[&](double x){out<<" "<<std::llround(x*1.e10);};
        out<<shell.size()<<" "<<active.size()<<"\n";
        for(auto& a:k.bare) {for(double x:a) put(x); out<<"\n";}
        for(auto p:shell) {
            put(p->diag-k.h.E);
            for(double x:p->back) put(x);
            for(double x:p->tail) put(x);
            out<<"\n";
        }
        for(auto p:active) {
            out<<ids.at(p);
            for(auto& e:p->edges) {out<<" "<<ids.at(e.next); put(e.weight);}
            out<<"\n";
        }
        if(!out) die("witness write failed");
    }
    Mat lower{};
    double r2=0;
    for(auto p:shell) for(int i=0;i<3;++i) {
        r2+=p->temp[i]*p->temp[i];
        for(int j=0;j<3;++j) lower[i][j]+=p->back[i]*p->tail[j]+p->tail[i]*p->temp[j];
    }
    Result r=match(k.h,k.bare,lower);
    printf("# ball=%d active=%zu shell_included=%zu far=%d iterations=%d error_sigma=%.12g\n",
           depth,active.size(),shell.size(),k.max_site,it,10*r2);
    printf("A");
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) printf(" %.16g",k.bare[i][j]+lower[i][j]);
    printf("\nBALL %.15g %.15g %.15g %.15g %.15g\n",r.t.real(),r.t.imag(),std::norm(r.t),r.det,r.cof);
    return 0;
}
struct Bin { double empty=0; Vec sum{}; };
using Batch=std::array<Bin,3>;
}
static int scattering() {
    using namespace scatter;
    for(size_t i=2;i<argv_all.size();i+=2) {
        const std::set<std::string> options={"--length","--radius","--interaction","--potential",
            "--energy","--coupling","--bins","--sweeps","--seed","--check","--tail","--verify-ball","--witness","--target","--hop","--three","--limit"};
        if(argv_all[1]!="--scatter" || !options.count(argv_all[i]) || i+1>=argv_all.size())
            die("use --scatter first, followed by scattering options with values");
    }
    if(has("--witness") && !has("--verify-ball")) die("--witness needs --verify-ball");
    const auto target=arg("--target","edge");
    if(target!="edge" && target!="ring") die("expected edge or ring");
    const bool bulk=target=="ring";
    if(!bulk && (has("--hop") || has("--three"))) die("--hop and --three require --target ring");
    int L=argd("--length",8),depth=argd("--tail",bulk?8:20),radius=argd("--radius",14);
    int bins=argd("--bins",32),cycles=argd("--sweeps",96000),check=argd("--check",0);
    unsigned long seed=argd("--seed",1);
    if(depth<0 || bins<2 || cycles<bins || cycles%bins || check<0) die("need equal nonempty bins, nonnegative tail and check");
    Chain h(L,radius,argd("--interaction",bulk?6.5:1),argd("--potential",bulk?4.23:2.923),
            argd("--energy",bulk?0:-1.8),argd("--coupling",bulk?2.04:2.4),bulk,argd("--hop",.75),argd("--three",0));
    if(has("--limit")) {
        if(!bulk || arg("--limit","")!="2") die("only --limit 2 for ring comparisons");
        h.pair_limit=true;
    }
    if(bulk) printf("# target=ring hop=%.12g three=%.12g limit=%s\n",h.hop,h.three,h.pair_limit?"2":"none");
    if(has("--verify-ball")) {
        Kernel check_kernel(h,0);
        return verify_ball(check_kernel,argd("--verify-ball",0));
    }
    Kernel k(h,depth);
    Sampler s(h.m,1,seed);
    s.resolvent=true; s.energy=h.E;
    s.menu={10}; // fixed source; the native append/retract worm alone is irreducible
    s.cached_energy=[&](const int* z){return k.row(z).diag;};
    s.projected_head=[&](const int* z,int& t) -> double {
        Row& r=k.row(z);
        if(!r.sum) return -INFINITY;
        if(t<0) {
            double x=s.U()*r.sum;
            for(auto& e:r.edges) if((x-=e.weight)<=0) { t=e.label; return std::log(e.weight/r.sum); }
            t=r.edges.back().label;
        }
        for(auto& e:r.edges) if(e.label==t) return std::log(e.weight/r.sum);
        die("invalid reverse worm proposal"); return 0.;
    };
    printf("# L=%d u=%.12g g=%.12g E=%.12g V=%.12g radius=%d tail=%d cycles=%d bins=%d seed=%lu\n",
           L,h.u,h.g,h.E,h.V,radius,depth,cycles,bins,seed);
    std::vector<Batch> data(bins);
    long steps=0, checks=0;
    double maxdev=0;
    int far=0,occ=0;
    for(int a=0;a<3;++a) {
        s.root=k.src[a]->z;
        for(auto& batch:data) {
            s.full_rebuild();
            Bin& bin=batch[a];
            // A cycle includes its initial empty word, up to (excluding) the next empty word.
            for(int n=0;n<cycles/bins;++n) {
                ++bin.empty;
                do {
                    s.step(); ++steps;
                    if(check && steps%check==0) {
                        double dev=s.check();
                        if(!(dev<1e-8)) die("resolvent trace check failed");
                        maxdev=std::max(maxdev,dev); ++checks;
                    }
                    if(!s.q()) break;
                    const int* z=s.st(s.q());
                    auto& r=k.row(z);
                    int count=0;
                    for(int i=0;i<L;++i) if(z[i]) {++count; far=std::max(far,h.distance(i));}
                    occ=std::max(occ,count);
                    for(int b=0;b<3;++b) bin.sum[b]+=h.scale(a)*r.tail[b];
                } while(true);
            }
        }
    }
    Mat total=k.short_sum;
    for(auto& batch:data) for(int a=0;a<3;++a) for(int b=0;b<3;++b)
        total[a][b]+=batch[a].sum[b]/cycles;
    auto output=[&](const char* key,int i,const Mat& m) {
        printf("%s %d",key,i);
        for(auto& row:m) for(double x:row) printf(" %.16g",x);
        puts("");
    };
    output("BARE",0,k.bare);
    output("SHORT",0,k.short_sum);
    output("SIGMA",0,total);
    using Stats=std::array<double,6>;
    auto calc=[&](const Mat& s) {
        Result r=match(h,k.bare,s);
        return Stats{r.t.real(),r.t.imag(),std::norm(r.t),std::norm(r.t-1.),r.det,r.cof};
    };
    auto value=calc(total);
    Stats mean{},var{};
    std::vector<Stats> leave;
    for(int i=0;i<bins;++i) {
        Mat jk=total, block=k.short_sum;
        for(int a=0;a<3;++a) for(int b=0;b<3;++b) {
            block[a][b]+=data[i][a].sum[b]/data[i][a].empty;
            jk[a][b]+=(total[a][b]-block[a][b])/(bins-1);
        }
        output("BATCH",i,block);
        leave.push_back(calc(jk));
        for(size_t j=0;j<mean.size();++j) mean[j]+=leave.back()[j]/bins;
    }
    for(auto v:leave) for(size_t j=0;j<mean.size();++j)
        var[j]+=(v[j]-mean[j])*(v[j]-mean[j])*(bins-1)/bins;
    const char* names[]={"t_re","t_im","T","R","det","cofactor"};
    for(size_t j=0;j<mean.size();++j) printf("RESULT %s %.14g %.6g\n",names[j],value[j],std::sqrt(var[j]));
    printf("# steps=%ld app=%ld ret=%ld qmax=%ld far=%d occ=%d rows=%zu checks=%ld maxdev=%.3g\n",
           steps,s.acc[MV_WORM_APP],s.acc[MV_WORM_RET],s.qmax,far,occ,k.cache.size(),checks,maxdev);
    return 0;
}
