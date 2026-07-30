clearvars -except
clc
warning('off');
%% Parameter.
%   index     : The dataset to be used, when index=1, use FashionMNIST dataset
%               when index=2, use OrganSMNIST dataset.
%   r         : Step factor
%   maxiteropt: Maximum iteration alloted to the method
%   outer     : The number of independent runs
%   trigger   : Whether to enable the indicator array of each method, where
%               when 1∈trigger, enable the K-means method
%               when 3∈trigger, enable the Semi-NMF method
%               when 5∈trigger, enable the DHGLpSNMF method
%               when 15∈trigger, enable the GNMFOS method
%               when 14∈trigger, enable the Semi-GNMFSCV method
%               when 16∈trigger, enable the Semi-GNMFOSV method
%               when 19∈trigger, enable the COSNMF method
%               when 17∈trigger, enable the l1-GCOSNMF method
%               when 18∈trigger, enable the GOSNMF method
%               when 12∈trigger, enable the GCOSNMF method
%   percent   : The cardinality ratio
%   alphat    : The graph regularization parameter
%   stopindex : The indicator of the stop condition.
%               To set the specific termination condition, see the 'stopcheck' function for details.
%               The default termination condition is: epsilon<1e-5 or maxiteropt>8000
%% Display
%   accmean   : The average ACC values of all methods
%   rdxmean   : The average ARI values of all methods
%   nmimean   : The average NMI values of all methods

%% Parameter settings
rng('shuffle')
index=1;
r=1.05;
maxiteropt=8000;
outer=10;
trigger=[1,3,5,15,14,16,19,17,18,12];
percent=0.65;
alphat=300;
lamda=[1,1,0];
stopindex=4;



%% Select dataset
[ngmar,N,~,y]=readfile(index);




for j=1:outer
%% Init and solving
for i=1:length(trigger)
    var=[];
    feature=size(ngmar,1);
    sample=size(ngmar,2);
    rank=min([N,feature,sample]);

    if(trigger(i)==12 || trigger(i)==17 || trigger(i)==18 || trigger(i)==19)
        var{1}=rand(feature,rank);
        [V,~]=qr(randn(sample,rank),0);
        var{2}=V';
    elseif(trigger(i)==5)
        hidden=max(250,rank);
        var{1}=randn(feature,hidden);
        var{1}=var{1}/max(norm(var{1},'fro'),eps);
        var{2}=randn(hidden,rank);
        var{2}=var{2}/max(norm(var{2},'fro'),eps);
        var{3}=rand(rank,sample);
    elseif(trigger(i)==3 || trigger(i)==14 || trigger(i)==16)
        var{1}=randn(feature,rank);
        var{1}=var{1}/max(norm(var{1},'fro'),eps);
        var{2}=rand(rank,sample);
    else
        var{1}=rand(feature,rank);
        var{2}=rand(rank,sample);
    end

    if(trigger(i)==12 || trigger(i)==19)
        aa=ceil(numel(var{1})*percent);
    else
        aa=0;
    end

    [datas{i},varss{i}]=ALGOchoose(var,ngmar,aa,maxiteropt,trigger(i),stopindex,r,alphat,lamda);
end
datas{length(trigger)+1}=varss;



%% Clustering
for i=1:length(trigger)
    vars1=datas{length(trigger)+1};
    vars11=vars1{i};
    vartemp=vars11{end};
    [acc(j,i),rdx(j,i),NMIs(j,i)]=clustermeans(vartemp{end}',N,y);
end

    datass{j}=datas;

end



%% Display results
accmean=mean(acc)
rdxmean=mean(rdx)
nmimean=mean(NMIs)
