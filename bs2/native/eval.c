/* Freestanding evaluator: no CRT, filesystem, networking, or global state. */
typedef unsigned long long U64;
typedef struct { U64 lo, hi; } Bits;
int _fltused = 0;
static Bits bxor(Bits a,Bits b){Bits r={a.lo^b.lo,a.hi^b.hi};return r;}
static Bits band(Bits a,Bits b){Bits r={a.lo&b.lo,a.hi&b.hi};return r;}
static Bits bor(Bits a,Bits b){Bits r={a.lo|b.lo,a.hi|b.hi};return r;}
static Bits without(Bits a,Bits b){Bits r={a.lo&~b.lo,a.hi&~b.hi};return r;}
static Bits shl(Bits a,int n){Bits r={a.lo<<n,((a.hi<<n)|(a.lo>>(64-n)))&((1ULL<<57)-1)};return r;}
static Bits shr(Bits a,int n){Bits r={(a.lo>>n)|(a.hi<<(64-n)),a.hi>>n};return r;}
static Bits cell(int i){Bits r={0,0};if(i<64)r.lo=1ULL<<i;else r.hi=1ULL<<(i-64);return r;}
static int count(Bits a){return __builtin_popcountll(a.lo)+__builtin_popcountll(a.hi);}
static int any(Bits a){return a.lo!=0||a.hi!=0;}
static int min_int(int a,int b){return a<b?a:b;}
static double max_double(double a,double b){return a>b?a:b;}
static Bits expand(Bits a,Bits left,Bits right){
    return bor(bor(shl(without(a,right),1),shr(without(a,left),1)),bor(shl(a,11),shr(a,11)));
}
__declspec(dllexport) double strategy_raw(const int *data,int n0,int n1,int nf,
                                        int health0,int health1,double log0,double log1){
    Bits zero={0,0},full={~0ULL,(1ULL<<57)-1},left={0,0},blocked={0,0},food={0,0};
    for(int y=0;y<11;y++)left=bor(left,cell(11*y));
    Bits right=shl(left,10);
    const int *b0=data,*b1=data+n0,*foods=data+n0+n1;
    for(int i=0;i<n0-1;i++)blocked=bor(blocked,cell(b0[i]));
    for(int i=0;i<n1-1;i++)blocked=bor(blocked,cell(b1[i]));
    Bits heads0=cell(b0[0]),heads1=cell(b1[0]);
    blocked=without(blocked,bor(heads0,heads1));
    for(int i=0;i<nf;i++)food=bor(food,cell(foods[i]));
    Bits free0=bxor(full,bor(blocked,heads1)),free1=bxor(full,bor(blocked,heads0));
    Bits seen0=zero,seen1=zero,a=heads0,b=heads1;
    int territory0=0,territory1=0,d0=121,d1=121;
    for(int t=0;t<122&&(any(a)||any(b));t++){
        territory0+=count(without(without(a,seen1),b));
        territory1+=count(without(without(b,seen0),a));
        int ties=count(band(a,b));
        if(n0>n1)territory0+=ties;
        if(n1>n0)territory1+=ties;
        if(d0==121&&any(band(a,food)))d0=t;
        if(d1==121&&any(band(b,food)))d1=t;
        seen0=bor(seen0,a);seen1=bor(seen1,b);
        a=without(band(expand(a,left,right),free0),seen0);
        b=without(band(expand(b,left,right),free1),seen1);
    }
    int lengths[2]={n0,n1},health[2]={health0,health1},dist[2]={d0,d1};
    int areas[2]={count(seen0),count(seen1)},territory[2]={territory0,territory1};
    double logs[2]={log0,log1},score[2];
    for(int i=0;i<2;i++){
        double trap=max_double(0,lengths[i]+2-areas[i])/(lengths[i]>3?lengths[i]:3);
        double hunger=max_double(0,dist[i]+3-health[i])/12.0;
        double cost=min_int(dist[i],40)*(0.012+max_double(0,55-health[i])/500.0);
        if(dist[i]==121)cost=max_double(0,40-health[i])/22.0;
        score[i]=territory[i]*0.022+min_int(areas[i],lengths[i]+12)*0.012
                 +logs[i]-2.8*trap-1.8*hunger-cost+health[i]*0.0015;
    }
    return (score[0]-score[1])*0.7;
}
