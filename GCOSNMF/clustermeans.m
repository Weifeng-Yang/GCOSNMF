function [acc,rdx,NMIs,accstd,rdxstd,NMIstd]=clustermeans(vartemp,N,y)
        len=10;
        acctemp=zeros(1,len);
        rdxtemp=zeros(1,len);
        NMItemp=zeros(1,len);

        for k=1:len
        cluster=kmeans(vartemp,N,'Distance','cosine','Maxiter',1000,'Start','plus');
        acctemp(k)=cluster_acc(y,cluster);
        rdxtemp(k)=ARindex(y,cluster,'adjusted');
        NMItemp(k)=NMI(y,cluster);
        end

        acc=mean(acctemp);
        rdx=mean(rdxtemp);
        NMIs=mean(NMItemp);
        accstd=std(acctemp);
        rdxstd=std(rdxtemp);
        NMIstd=std(NMItemp);
end
