%   R         : Rank of matrix factorization
function [ngmar,R,dimension,tlabel]=readfile(i)
  if(i==1)
   E=load('.\Data\FashionMnist.mat');
   ngmar=double(E.fea);
   label=double(E.gnd);


   ngmar=normalize(ngmar,'range');


   tlabel=double(label);
   R=length(unique(tlabel));
   if(find(tlabel==0)~=0)
       tlabel=tlabel(:,1)+1;
   end


   len=20;
   labelu=unique(tlabel);
   stream=RandStream('mt19937ar','Seed',2604);
   id=[];
   for j=1:R
       temp=find(tlabel==labelu(j));
       number=min(len,length(temp));
       order=randperm(stream,length(temp),number);
       id=[id;temp(order)];
   end
   tlabel=tlabel(id);
   ngmart=ngmar(:,id);
   ngmar=ngmart;




  elseif(i==2)
   E=load('.\Data\organsmnist.mat');
   ngmar=double(cat(1,E.train_images,E.val_images,E.test_images));
   label=double([E.train_labels;E.val_labels;E.test_labels]);


   ngmar=reshape(ngmar,size(ngmar,1),[])';
   ngmar=normalize(ngmar,'range');


   tlabel=double(label);
   R=length(unique(tlabel));
   if(find(tlabel==0)~=0)
       tlabel=tlabel(:,1)+1;
   end


   len=20;
   labelu=unique(tlabel);
   stream=RandStream('mt19937ar','Seed',2609);
   id=[];
   for j=1:R
       temp=find(tlabel==labelu(j));
       number=min(len,length(temp));
       order=randperm(stream,length(temp),number);
       id=[id;temp(order)];
   end
   tlabel=tlabel(id);
   ngmart=ngmar(:,id);
   ngmar=ngmart;




  end


       dimension(1)=100;
       dimension(2)=ceil(size(ngmar,2)/4);
       dimension(end+1)=size(ngmar,2);
       dimension=[size(ngmar,1),dimension];

end
